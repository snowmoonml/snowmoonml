-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local forward_ad = require("snowmoon.autograd.forward")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { affine = true, device = true, epsilon = true, momentum = true }

local function update_statistics(running_mean, running_var, mean, variance, count, rate)
    local corrected_variance = variance * (count / (count - 1))
    registry.copy_into(running_mean, running_mean * (1 - rate) + mean * rate)
    registry.copy_into(running_var, running_var * (1 - rate) + corrected_variance * rate)
end

local function channels(value, width)
    local state = tensor.state(value)
    if state.buffer.dtype == "bfloat16" then
        value = value:cast("float32")
    elseif not layout.is_contiguous(state) then
        value = value:clone({ memory_format = "contiguous" })
    end
    return value:reshape({ state.count / width, width })
end

local function normalize(input, width, weight, bias, epsilon, mean, variance)
    local x = channels(input, width)
    mean = mean or x:mean(1)
    local centered = x - mean
    variance = variance or (centered * centered):mean(1)
    local divisor = (variance + epsilon):sqrt()
    local output = centered / divisor
    if weight then output = output * weight + bias end
    output = output:reshape(input:shape())
    if input:dtype() == "bfloat16" then output = output:cast("bfloat16") end
    return output, mean, variance, divisor
end

local recompute = {
    name = "batch_norm_recompute",
    save_inputs = function(parents)
        if parents[1] then return { 1, 2 } end
        if parents[2] then return { 1 } end
    end,
    backward = function(gradient, node)
        local input, weight = unpack(node.arguments)
        local plan = node.plan
        local dy = channels(gradient, plan.width)
        local total = dy:sum(1)
        local normalized = (channels(input, plan.width) - plan.mean) / plan.divisor
        local weighted = (dy * normalized):sum(1)
        local dx
        if node.parents[1] then
            dx = (dy - total / plan.count - normalized * (weighted / plan.count)) / plan.divisor
            if weight then dx = dx * weight end
            dx = dx:reshape(input:shape())
        end
        return dx, node.parents[2] and weighted, node.parents[3] and total
    end,
}

local function training_forward(input, weight, bias, running_mean, running_var, rate, epsilon)
    local state = tensor.state(input)
    local width = state.shape[#state.shape]
    local count = state.count / width
    local selected = tape.recording() and not registry.higher_order()
        and (tape.tracks(input) or tape.tracks(weight)) and policy.select("batch_norm", state.count * 4)
    local output, mean, variance, divisor
    if selected then
        output, mean, variance, divisor = tape.no_grad(normalize, input, width, weight, bias, epsilon)
        tape.record(recompute, 3, output, { mean = mean, divisor = divisor, width = width, count = count },
            input, weight, bias)
    else
        output, mean, variance = normalize(input, width, weight, bias, epsilon)
    end
    if rate ~= 0 then
        if forward_ad.active() then
            forward_ad.suspend(tape.no_grad, update_statistics,
                running_mean, running_var, mean, variance, count, rate)
        else
            tape.no_grad(update_statistics, running_mean, running_var, mean, variance, count, rate)
        end
    end
    return output
end

-- Keep the running-stat writes ordered in a compiled training forward. Select
-- the backward policy during replay, when the caller's tape and policy are active.
local train = registry.register_extension("batch_norm_training", function(input, ...)
    local record, transform = capture.current()
    if not record then return training_forward(input, ...) end
    assert(transform == "sm.jit", "BatchNorm training capture requires sm.jit")
    local output = tensor.symbolic(input:shape(), input:device(), input:dtype())
    record("batch_norm_training", output, nil, input, ...)
    return output
end)

local function forward(self, input)
    local training = self:training_mode()
    assert(training ~= nil, "BatchNorm needs a training mode: use model:train(), model:eval(), "
        .. "or pass { training = true } or { training = false } to model:call")

    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "bfloat16", "BatchNorm input must be a float32 or bfloat16 tensor")
    local shape, width = state.shape, self._width
    assert(#shape >= 2 and shape[#shape] == width, "BatchNorm expects its channels on the last axis of a rank-2 or higher tensor")
    assert(state.buffer.device == self.running_mean:device(), "BatchNorm input and layer must be on the same device")
    local count = state.count / width
    assert(not training or count > 1, "BatchNorm training requires more than one value per channel")

    if training then
        return train(input, self.weight, self.bias, self.running_mean, self.running_var, self._momentum, self._epsilon)
    end
    return (normalize(input, width, self.weight, self.bias, self._epsilon, self.running_mean, self.running_var))
end

return function(width, options)
    assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
        "BatchNorm channels must be a positive integer")
    if options == nil then options = {} end
    binding.options(options, fields, "BatchNorm")
    assert(options.affine == nil or type(options.affine) == "boolean", "BatchNorm affine must be a boolean")
    local epsilon = options.epsilon
    if epsilon == nil then epsilon = 1e-5 end
    assert(type(epsilon) == "number", "BatchNorm epsilon must be positive and finite in float32")
    epsilon = dtype.scalar(epsilon)
    assert(epsilon > 0 and epsilon < math.huge, "BatchNorm epsilon must be positive and finite in float32")
    local momentum = options.momentum
    if momentum == nil then momentum = 0.1 end
    assert(type(momentum) == "number" and momentum >= 0 and momentum <= 1,
        "BatchNorm momentum must be between 0 and 1")

    local layer = Module(forward)
    layer._width, layer._epsilon, layer._momentum = width, epsilon, momentum
    local shape, config = { width }, { device = options.device, dtype = "float32" }
    if options.affine ~= false then
        layer:register_parameter("weight", tape.require_grad(tensor.full(shape, 1, config), true))
        layer:register_parameter("bias", tape.require_grad(tensor.full(shape, 0, config), true))
    end
    return layer:register_buffer("running_mean", tensor.full(shape, 0, config))
        :register_buffer("running_var", tensor.full(shape, 1, config))
end
