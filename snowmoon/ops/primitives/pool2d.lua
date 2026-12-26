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

local function axis_bounds(plan, index, axis)
    local size = axis == 2 and plan.input_shape[2] or plan.input_shape[3]
    local kernel = axis == 2 and plan.kh or plan.kw
    local stride = axis == 2 and plan.sh or plan.sw
    local padding = axis == 2 and plan.ph or plan.pw
    local origin = index * stride - padding
    return math.max(0, origin), math.min(size, origin + kernel)
end

local function axis_divisor(plan, index, axis)
    local size = axis == 2 and plan.input_shape[2] or plan.input_shape[3]
    local kernel = axis == 2 and plan.kh or plan.kw
    local stride = axis == 2 and plan.sh or plan.sw
    local padding = axis == 2 and plan.ph or plan.pw
    if plan.include_padding then
        local origin = index * stride - padding
        return math.min(size + padding, origin + kernel) - origin
    end
    local first, last = axis_bounds(plan, index, axis)
    return last - first
end

local function axis_matrix(plan, axis, device, format)
    local size = axis == 2 and plan.input_shape[2] or plan.input_shape[3]
    local grid = axis == 2 and plan.shape[2] or plan.shape[3]
    local values = {}
    for index = 0, grid - 1 do
        local factor = 1 / axis_divisor(plan, index, axis)
        local row = index * size
        for input = 0, size - 1 do values[row + input + 1] = 0 end
        local first, last = axis_bounds(plan, index, axis)
        for input = first, last - 1 do values[row + input + 1] = factor end
    end
    return tensor.new(values, { grid, size }, { dtype = format or "float32", device = device })
end

local function winner_tensor(plan)
    local state = assert(plan.winners, "max pooling winners are unavailable")
    return tensor.alias(state, state.shape, state.strides, state.offset, state.count)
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
    name = "pool2d", arity = 1, parameters = 9, internal = true, float64 = true, shape = shape,
    jvp = function(d, _, plan, input, kh, kw, sh, sw, ph, pw, maximum, include_padding, ceil_mode)
        local tangent = d[1] or tensor.full_like(input, 0, input:dtype())
        if maximum then
            local winners = registry.call("cast", registry.call("add",
                registry.call("cast", winner_tensor(plan), "float64"), 1), "int64")
            local batch, height, width, channels = unpack(plan.input_shape)
            local out_h, out_w = plan.shape[2], plan.shape[3]
            local indices = registry.call("reshape", winners, { batch, out_h * out_w, channels })
            local flat = registry.call("reshape", tangent:contiguous(), { batch, height * width, channels })
            return registry.call("reshape", registry.call("gather", flat, indices, 2), plan.shape)
        end
        return registry.call("pool2d", tangent, kh, kw, sh, sw, ph, pw, false, include_padding, ceil_mode)
    end,
    forward = { cpu = cpu.forward, cuda = cuda.forward },
    forward_tracked = { cpu = tracked(cpu), cuda = tracked(cuda) },
    backward = function(gradient, node)
        local device = gradient:device()
        local result = tensor.empty(node.plan.input_shape, device, gradient:dtype())
        local backend = device == "cuda" and cuda or cpu
        backend.backward(tensor.state(result), node.plan, tensor.state(gradient))
        return result
    end,
    higher_order = function(gradient, node)
        local plan = node.plan
        if plan.maximum then
            local winners = registry.call("cast", registry.call("add",
                registry.call("cast", winner_tensor(plan), "float64"), 1), "int64")
            local batch, height, width, channels = unpack(plan.input_shape)
            local out_h, out_w = plan.shape[2], plan.shape[3]
            local indices = registry.call("reshape", winners, { batch, out_h * out_w, channels })
            local zeros = tensor.full({ batch, height * width, channels }, 0,
                { device = gradient:device(), dtype = gradient:dtype() })
            local values = registry.call("reshape", gradient:contiguous(), { batch, out_h * out_w, channels })
            local scattered = registry.call("scatter_add", zeros, indices, values, 2)
            return registry.call("reshape", scattered, { batch, height, width, channels })
        end
        local batch, height, width, channels = unpack(plan.input_shape)
        local out_h, out_w = plan.shape[2], plan.shape[3]
        local device, format = gradient:device(), gradient:dtype()
        local width_matrix = axis_matrix(plan, 3, device, format):transpose(1, 2)
        local height_matrix = axis_matrix(plan, 2, device, format):transpose(1, 2)
        local stage = gradient:contiguous():reshape({ batch * out_h, out_w, channels })
        stage = registry.call("matmul", width_matrix:expand({ batch * out_h, width, out_w }), stage)
        stage = stage:reshape({ batch, out_h, width, channels })
        stage = stage:reshape({ batch, out_h, width * channels })
        stage = registry.call("matmul", height_matrix:expand({ batch, height, out_h }), stage)
        return stage:reshape({ batch, height, width, channels })
    end,
}
