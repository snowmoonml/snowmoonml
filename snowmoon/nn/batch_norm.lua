-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local forward_ad = require("snowmoon.autograd.forward")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local cpu_layer_norm = require("snowmoon.backend.cpu.layer_norm")
local cuda_batch_norm = require("snowmoon.backend.cuda.batch_norm")
local cpu_batch_norm = require("snowmoon.backend.cpu.batch_norm")

local function plain_shape(inputs, epsilon, label)
    local input, mean_value, variance = inputs[1], inputs[2], inputs[3]
    local shape = input.shape
    local width = shape[#shape]
    assert(type(width) == "number" and width > 0, label .. " input width must be positive")
    for _, value in ipairs({ mean_value, variance }) do
        local count = 1
        for _, extent in ipairs(value.shape) do count = count * extent end
        assert(count == width, label .. " parameter shape mismatch")
    end
    local rows = input.count / width
    return { shape = shape, width = width, rows = rows, count = input.count, epsilon = epsilon }
end

registry.define{
    name = "batch_norm_eval_plain_cpu_rows", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, epsilon) return plain_shape(inputs, epsilon, "batch_norm_eval_plain_cpu_rows") end,
    forward = { cpu = cpu_layer_norm.batch_norm_eval_forward_plain },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local variance = node.arguments[3]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_layer_norm.batch_norm_eval_backward_input_plain(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), tensor.state(variance))
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_eval_plain_cuda_rows", arity = 3, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon) return plain_shape(inputs, epsilon, "batch_norm_eval_plain_cuda_rows") end,
    forward = { cuda = cuda_batch_norm.forward_plain },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local input_tensor = node.arguments[1]
        local inputs = { tensor.state(input_tensor), tensor.state(node.arguments[2]), tensor.state(node.arguments[3]) }
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_batch_norm.backward_input_plain(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), inputs)
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_train_plain_cuda_rows", arity = 3, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon) return plain_shape(inputs, epsilon, "batch_norm_train_plain_cuda_rows") end,
    forward = { cuda = cuda_batch_norm.forward_training_plain },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local input_tensor, mean_tensor, variance_tensor = unpack(node.arguments)
        local inputs = { tensor.state(input_tensor), tensor.state(mean_tensor), tensor.state(variance_tensor) }
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_batch_norm.backward_training_input_plain(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), inputs)
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_train_plain_cpu_rows", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, epsilon) return plain_shape(inputs, epsilon, "batch_norm_train_plain_cpu_rows") end,
    forward = { cpu = cpu_batch_norm.forward_plain },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local input_tensor, mean_tensor, variance_tensor = unpack(node.arguments)
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_batch_norm.backward_input_plain(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(input_tensor), tensor.state(mean_tensor), tensor.state(variance_tensor))
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_train_cuda_rows", arity = 5, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
        local shape = input.shape
        local width = shape[#shape]
        assert(type(width) == "number" and width > 0, "batch_norm_train_cuda_rows input width must be positive")
        for _, value in ipairs({ weight, bias, mean_value, variance }) do
            local count = 1
            for _, extent in ipairs(value.shape) do count = count * extent end
            assert(count == width, "batch_norm_train_cuda_rows parameter shape mismatch")
        end
        local rows = input.count / width
        return { shape = shape, width = width, rows = rows, count = input.count, epsilon = epsilon }
    end,
    forward = { cuda = cuda_batch_norm.forward_training },
    save_inputs = { 1, 2, 3, 4, 5 },
    backward = function(gradient, node)
        local input_tensor, weight_tensor, bias_tensor, mean_tensor, variance_tensor = unpack(node.arguments)
        local inputs = { tensor.state(input_tensor), tensor.state(weight_tensor), tensor.state(bias_tensor),
            tensor.state(mean_tensor), tensor.state(variance_tensor) }
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_batch_norm.backward_training_input(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), inputs)
        local weight_gradient = tensor.empty(tensor.state(weight_tensor).shape, "cuda", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias_tensor).shape, "cuda", "float32")
        cuda_batch_norm.backward_training_weight(tensor.state(weight_gradient), tensor.state(bias_gradient),
            node.plan, tensor.state(gradient), inputs)
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_train_cpu_rows", arity = 5, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
        local shape = input.shape
        local width = shape[#shape]
        assert(type(width) == "number" and width > 0, "batch_norm_train_cpu_rows input width must be positive")
        for _, value in ipairs({ weight, bias, mean_value, variance }) do
            local count = 1
            for _, extent in ipairs(value.shape) do count = count * extent end
            assert(count == width, "batch_norm_train_cpu_rows parameter shape mismatch")
        end
        local rows = input.count / width
        return { shape = shape, width = width, rows = rows, epsilon = epsilon }
    end,
    forward = { cpu = cpu_batch_norm.forward },
    save_inputs = { 1, 2, 3, 4, 5 },
    backward = function(gradient, node)
        local input_tensor, weight_tensor, bias_tensor, mean_tensor, variance_tensor = unpack(node.arguments)
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_batch_norm.backward_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(input_tensor), tensor.state(weight_tensor), tensor.state(mean_tensor),
            tensor.state(variance_tensor))
        local weight_gradient = tensor.empty(tensor.state(weight_tensor).shape, "cpu", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias_tensor).shape, "cpu", "float32")
        cpu_batch_norm.backward_weight(tensor.state(weight_gradient), tensor.state(bias_gradient), node.plan,
            tensor.state(gradient), tensor.state(input_tensor), tensor.state(mean_tensor),
            tensor.state(variance_tensor))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_eval_cuda_rows", arity = 5, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
        local shape = input.shape
        local width = shape[#shape]
        assert(type(width) == "number" and width > 0, "batch_norm_eval_cuda_rows input width must be positive")
        for _, value in ipairs({ weight, bias, mean_value, variance }) do
            local count = 1
            for _, extent in ipairs(value.shape) do count = count * extent end
            assert(count == width, "batch_norm_eval_cuda_rows parameter shape mismatch")
        end
        local rows = input.count / width
        return { shape = shape, width = width, rows = rows, count = input.count, epsilon = epsilon }
    end,
    forward = { cuda = cuda_batch_norm.forward },
    save_inputs = { 1, 2, 3, 4, 5 },
    backward = function(gradient, node)
        local input_tensor, weight_tensor, bias_tensor, mean_tensor, variance_tensor = unpack(node.arguments)
        local inputs = { tensor.state(input_tensor), tensor.state(weight_tensor), tensor.state(bias_tensor),
            tensor.state(mean_tensor), tensor.state(variance_tensor) }
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_batch_norm.backward_input(tensor.state(input_gradient), node.plan, tensor.state(gradient), inputs)
        local weight_gradient = tensor.empty(tensor.state(weight_tensor).shape, "cuda", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias_tensor).shape, "cuda", "float32")
        cuda_batch_norm.backward_weight(tensor.state(weight_gradient), tensor.state(bias_gradient),
            node.plan, tensor.state(gradient), inputs)
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "batch_norm_eval_cpu_rows", arity = 5, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
        local shape = input.shape
        local width = shape[#shape]
        assert(type(width) == "number" and width > 0, "batch_norm_eval_cpu_rows input width must be positive")
        for _, value in ipairs({ weight, bias, mean_value, variance }) do
            local count = 1
            for _, extent in ipairs(value.shape) do count = count * extent end
            assert(count == width, "batch_norm_eval_cpu_rows parameter shape mismatch")
        end
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cpu = cpu_layer_norm.batch_norm_eval_forward },
    save_inputs = { 1, 2, 3, 4, 5 },
    backward = function(gradient, node)
        local weight = node.arguments[2]
        local variance = node.arguments[5]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_layer_norm.batch_norm_eval_backward_input(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), tensor.state(node.arguments[1]), tensor.state(weight), tensor.state(variance))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        local bias_gradient = tensor.empty(tensor.state(node.arguments[3]).shape, "cpu", "float32")
        cpu_layer_norm.batch_norm_eval_backward_weight(tensor.state(weight_gradient),
            tensor.state(bias_gradient), node.plan, tensor.state(gradient), tensor.state(node.arguments[1]),
            tensor.state(node.arguments[4]), tensor.state(variance))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

local fields = { affine = true, device = true, dtype = true, epsilon = true, momentum = true,
    weight = true, bias = true }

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
    if not selected and (state.buffer.device == "cpu" or state.buffer.device == "cuda")
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and weight ~= nil and bias ~= nil and state.count > 0 and layout.is_contiguous(state)
        and layout.is_contiguous(tensor.state(weight)) and layout.is_contiguous(tensor.state(bias))
        and tensor.state(weight).buffer.dtype == "float32" and tensor.state(bias).buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local target = state.buffer.device
        mean = tensor.empty({ width }, target, "float32")
        variance = tensor.empty({ width }, target, "float32")
        if target == "cuda" then
            output = registry.call("batch_norm_train_cuda_rows", input, weight, bias, mean, variance, epsilon)
        else
            local wide_input = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
            output = registry.call("batch_norm_train_cpu_rows", wide_input, weight, bias, mean, variance, epsilon)
            if state.buffer.dtype == "bfloat16" then output = output:cast("bfloat16") end
        end
    elseif not selected and (state.buffer.device == "cpu" or state.buffer.device == "cuda")
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and weight == nil and bias == nil and state.count > 0 and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local target = state.buffer.device
        mean = tensor.empty({ width }, target, "float32")
        variance = tensor.empty({ width }, target, "float32")
        if target == "cuda" then
            output = registry.call("batch_norm_train_plain_cuda_rows", input, mean, variance, epsilon)
        else
            local wide_input = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
            output = registry.call("batch_norm_train_plain_cpu_rows", wide_input, mean, variance, epsilon)
            if state.buffer.dtype == "bfloat16" then output = output:cast("bfloat16") end
        end
    elseif selected then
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

local function storage_cast(input, output)
    local state = tensor.state(input)
    if not state or not tensor.state(output) then return output end
    local storage = precision.activation_storage(state.buffer.device, state.buffer.dtype,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function batch_norm_forward(self, input)
    local training = self:training_mode()
    assert(training ~= nil, "BatchNorm needs a training mode: use model:train(), model:eval(), "
        .. "or pass { training = true } or { training = false } to model:call")

    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BatchNorm input must be a float32, float64, or bfloat16 tensor")
    local shape, width = state.shape, self._width
    if self._expected_ranks ~= nil then
        assert(self._expected_ranks[#shape], self._rank_name .. " expects " .. self._rank_description)
    end
    assert(#shape >= 2 and shape[#shape] == width, "BatchNorm expects its channels on the last axis of a rank-2 or higher tensor")
    assert(state.buffer.device == self.running_mean:device(), "BatchNorm input and layer must be on the same device")
    local count = state.count / width
    assert(not training or count > 1, "BatchNorm training requires more than one value per channel")

    local weight, bias = self.weight, self.bias
    if format == "float64" then
        if weight ~= nil and weight:dtype() ~= "float64" then weight = weight:cast("float64") end
        if bias ~= nil and bias:dtype() ~= "float64" then bias = bias:cast("float64") end
    else
        if weight ~= nil and weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
        if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    end
    if training then
        return train(input, weight, bias, self.running_mean, self.running_var, self._momentum, self._epsilon)
    end
    if state.buffer.device == "cuda" and (format == "float32" or format == "bfloat16")
        and self.weight == nil and self.bias == nil and state.count > 0
        and layout.is_contiguous(state)
        and tensor.state(self.running_mean).buffer.dtype == "float32"
        and tensor.state(self.running_var).buffer.dtype == "float32"
        and layout.is_contiguous(tensor.state(self.running_mean))
        and layout.is_contiguous(tensor.state(self.running_var))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return registry.call("batch_norm_eval_plain_cuda_rows", input, self.running_mean,
            self.running_var, self._epsilon)
    end
    if state.buffer.device == "cpu" and (format == "float32" or format == "bfloat16")
        and self.weight == nil and self.bias == nil and state.count > 0
        and layout.is_contiguous(state)
        and tensor.state(self.running_mean).buffer.dtype == "float32"
        and tensor.state(self.running_var).buffer.dtype == "float32"
        and layout.is_contiguous(tensor.state(self.running_mean))
        and layout.is_contiguous(tensor.state(self.running_var))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local wide_input = format == "bfloat16" and input:cast("float32") or input
        local output = registry.call("batch_norm_eval_plain_cpu_rows", wide_input,
            self.running_mean, self.running_var, self._epsilon)
        return format == "bfloat16" and output:cast("bfloat16") or output
    end
    if state.buffer.device == "cuda" and (format == "float32" or format == "bfloat16")
        and weight ~= nil and bias ~= nil and state.count > 0
        and layout.is_contiguous(state)
        and tensor.state(weight).buffer.dtype == "float32"
        and tensor.state(bias).buffer.dtype == "float32"
        and tensor.state(self.running_mean).buffer.dtype == "float32"
        and tensor.state(self.running_var).buffer.dtype == "float32"
        and layout.is_contiguous(tensor.state(weight))
        and layout.is_contiguous(tensor.state(bias))
        and layout.is_contiguous(tensor.state(self.running_mean))
        and layout.is_contiguous(tensor.state(self.running_var))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return registry.call("batch_norm_eval_cuda_rows", input, weight, bias,
            self.running_mean, self.running_var, self._epsilon)
    end
    if state.buffer.device == "cpu" and (format == "float32" or format == "bfloat16")
        and weight ~= nil and bias ~= nil and state.count > 0
        and layout.is_contiguous(state)
        and tensor.state(weight).buffer.dtype == "float32"
        and tensor.state(bias).buffer.dtype == "float32"
        and tensor.state(self.running_mean).buffer.dtype == "float32"
        and tensor.state(self.running_var).buffer.dtype == "float32"
        and layout.is_contiguous(tensor.state(weight))
        and layout.is_contiguous(tensor.state(bias))
        and layout.is_contiguous(tensor.state(self.running_mean))
        and layout.is_contiguous(tensor.state(self.running_var))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local wide_input = format == "bfloat16" and input:cast("float32") or input
        local output = registry.call("batch_norm_eval_cpu_rows", wide_input, weight, bias,
            self.running_mean, self.running_var, self._epsilon)
        return format == "bfloat16" and output:cast("bfloat16") or output
    end
    return (normalize(input, width, weight, bias, self._epsilon, self.running_mean, self.running_var))
end

local function forward(self, input)
    return storage_cast(input, batch_norm_forward(self, input))
end

local function functional_batch_norm_core(input, options)
    local state = assert(tensor.state(input), "batch_norm expects an input tensor")
    assert(options == nil or type(options) == "table", "batch_norm options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "weight" or key == "bias" or key == "running_mean" or key == "running_var"
            or key == "training" or key == "momentum" or key == "epsilon",
            "unknown batch_norm option: " .. tostring(key))
    end
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "batch_norm input must be float32, float64, or bfloat16")
    local rank = #state.shape
    assert(rank >= 2, "batch_norm expects a tensor with at least two dimensions")
    local width = state.shape[rank]
    local training = options.training
    if training == nil then training = false end
    assert(type(training) == "boolean", "batch_norm training must be a boolean")
    local epsilon = options.epsilon
    if epsilon == nil then epsilon = 1e-5 end
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "batch_norm epsilon must be positive and finite")
    local momentum = options.momentum
    if momentum == nil then momentum = 0.1 end
    assert(type(momentum) == "number" and momentum >= 0 and momentum <= 1,
        "batch_norm momentum must be between 0 and 1")
    local function optional(value, label, dtype_name)
        if value == nil then return nil end
        local current = assert(tensor.state(value), "batch_norm " .. label .. " must be a tensor")
        assert(layout.same_shape(current.shape, { width }), "batch_norm " .. label .. " must have shape {channels}")
        assert(current.buffer.device == state.buffer.device, "batch_norm " .. label .. " must share the input device")
        if dtype_name ~= nil then
            assert(current.buffer.dtype == dtype_name, "batch_norm " .. label .. " must be " .. dtype_name)
        end
        return value
    end
    local weight = optional(options.weight, "weight")
    local bias = optional(options.bias, "bias")
    if format == "float64" then
        if weight ~= nil and weight:dtype() ~= "float64" then weight = weight:cast("float64") end
        if bias ~= nil and bias:dtype() ~= "float64" then bias = bias:cast("float64") end
    else
        if weight ~= nil and weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
        if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    end
    local stats_dtype = format == "float64" and "float64" or "float32"
    local running_mean = optional(options.running_mean, "running_mean", stats_dtype)
    local running_var = optional(options.running_var, "running_var", stats_dtype)
    assert((running_mean == nil) == (running_var == nil), "batch_norm running_mean and running_var must be provided together")
    if not training then
        assert(running_mean ~= nil, "batch_norm evaluation requires running_mean and running_var")
        return (normalize(input, width, weight, bias, epsilon, running_mean, running_var))
    end
    local count = state.count / width
    assert(count > 1, "batch_norm training requires more than one value per channel")
    local rate = running_mean ~= nil and momentum or 0
    return training_forward(input, weight, bias, running_mean, running_var, rate, epsilon)
end

local function functional_batch_norm(input, options)
    return storage_cast(input, functional_batch_norm_core(input, options))
end

local BatchNorm = function(width, options)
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

    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    assert(options.affine ~= false or (options.weight == nil and options.bias == nil),
        "BatchNorm supplied parameters require affine=true")
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BatchNorm dtype must be float32, float64, or bfloat16")
    local target = binding.device(options.device, options.weight, options.bias)
    local layer = Module(forward)
    layer._width, layer._epsilon, layer._momentum = width, epsilon, momentum
    local shape = { width }
    local stats_config = { device = target, dtype = format == "float64" and "float64" or "float32" }
    if options.affine ~= false then
        local parameter_config = { device = target, dtype = format }
        local weight = options.weight ~= nil
            and binding.tensor(options.weight, shape, target, format, "BatchNorm weight")
            or tape.require_grad(tensor.full(shape, 1, parameter_config), true)
        local bias = options.bias ~= nil
            and binding.tensor(options.bias, shape, target, format, "BatchNorm bias")
            or tape.require_grad(tensor.full(shape, 0, parameter_config), true)
        layer:register_parameter("weight", weight)
        layer:register_parameter("bias", bias)
    end
    return layer:register_buffer("running_mean", tensor.full(shape, 0, stats_config))
        :register_buffer("running_var", tensor.full(shape, 1, stats_config))
end
return { new = BatchNorm, batch_norm = functional_batch_norm }
