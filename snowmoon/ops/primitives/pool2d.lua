-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.pool2d")
local cuda = require("snowmoon.backend.cuda.pool2d")
local tensor = require("snowmoon.core.tensor")
local registry = require("snowmoon.ops.registry")

local function extent(size, kernel, stride, padding, ceil_mode)
    local positions = (size + 2 * padding - kernel) / stride
    local count = 1 + (ceil_mode and math.ceil(positions) or math.floor(positions))
    if ceil_mode and (count - 1) * stride >= size + padding then count = count - 1 end
    return math.max(0, count)
end

local function shape(inputs, kh, kw, sh, sw, ph, pw, maximum, include_padding, ceil_mode)
    local input = inputs[1].shape
    assert(#input == 4 and input[2] > 0 and input[3] > 0, "pool2d expects [batch, height, width, channels] with positive spatial extents")
    assert(ceil_mode == nil or type(ceil_mode) == "boolean", "pool2d ceil_mode must be a boolean")
    local batch, height, width, channels = unpack(input)
    local out_h = extent(height, kh, sh, ph, ceil_mode)
    local out_w = extent(width, kw, sw, pw, ceil_mode)
    return { shape = { batch, out_h, out_w, channels }, input_shape = input, kh = kh, kw = kw,
        sh = sh, sw = sw, ph = ph, pw = pw, maximum = maximum, include_padding = include_padding,
        ceil_mode = ceil_mode == true }
end

local function tracked(backend)
    return function(output, plan, inputs)
        if plan.maximum then
            plan.winners = tensor.state(tensor.empty(plan.shape, output.buffer.device, "int64"))
        end
        backend.forward(output, plan, inputs)
    end
end

registry.define{
    name = "pool2d", arity = 1, parameters = 9, internal = true, shape = shape,
    jvp = function(d, _, _, input, kh, kw, sh, sw, ph, pw, maximum, include_padding, ceil_mode)
        if maximum then error("jvp is unavailable for max pooling", 0) end
        local tangent = d[1] or tensor.full_like(input, 0, "float32")
        return registry.call("pool2d", tangent, kh, kw, sh, sw, ph, pw, false, include_padding, ceil_mode)
    end,
    forward = { cpu = cpu.forward, cuda = cuda.forward },
    forward_tracked = { cpu = tracked(cpu), cuda = tracked(cuda) },
    backward = function(gradient, node)
        local device = gradient:device()
        local result = tensor.empty(node.plan.input_shape, device, "float32")
        local backend = device == "cuda" and cuda or cpu
        backend.backward(tensor.state(result), node.plan, tensor.state(gradient))
        return result
    end,
    higher_order = function(gradient, node)
        local plan = node.plan
        if plan.maximum then
            error("higher-order differentiation is unavailable for max pooling", 0)
        end
        if plan.ceil_mode then
            error("higher-order differentiation is unavailable for ceil-mode pooling", 0)
        end
        local input = node.arguments[1]
        local batch, height, width, channels = unpack(plan.input_shape)
        local out_h, out_w = plan.shape[2], plan.shape[3]
        local reshaped = gradient:reshape({ batch, out_h, out_w, 1, 1, channels })
        local weighted
        if plan.include_padding then
            weighted = reshaped / (plan.kh * plan.kw)
        else
            local ones = tensor.full_like(input, 1)
            local patches = registry.call("unfold2d", ones, plan.kh, plan.kw, plan.sh, plan.sw,
                plan.ph, plan.pw, 1, 1)
            local counts = patches:sum({ 4, 5 }, true)
            weighted = reshaped / counts
        end
        local expanded = weighted:expand({ batch, out_h, out_w, plan.kh, plan.kw, channels })
        return registry.call("fold2d", expanded, height, width, plan.sh, plan.sw,
            plan.ph, plan.pw, 1, 1)
    end,
}
