-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.volume")
local cuda = require("snowmoon.backend.cuda.volume")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function window_plan(shape, kernel, stride, padding, dilation, ceil_mode)
    local _, depth, height, width, channels = unpack(shape)
    assert(#shape == 5, "volume windows expect [batch, depth, height, width, channels]")
    local size, grid = { depth, height, width }, {}
    for axis = 1, 3 do
        local span = (kernel[axis] - 1) * dilation[axis] + 1
        local padded = size[axis] + 2 * padding[axis]
        assert(span < 2^53 and padded < 2^53, "volume window extent exceeds exact integer range")
        local positions = (padded - span) / stride[axis]
        local count = 1 + (ceil_mode and math.ceil(positions) or math.floor(positions))
        if ceil_mode and (count - 1) * stride[axis] >= size[axis] + padding[axis] then count = count - 1 end
        grid[axis] = math.max(0, count)
    end
    return { volume = size, grid = grid, channels = channels, kernel = kernel,
        stride = stride, padding = padding, dilation = dilation }
end

registry.define{
    name = "unfold3d", arity = 1, parameters = 4, internal = true, bfloat16 = true,
    jvp = function(d, _, _, _, ...) return registry.call("unfold3d", d[1], ...) end,
    shape = function(inputs, kernel, stride, padding, dilation)
        local input = inputs[1].shape
        local plan = window_plan(input, kernel, stride, padding, dilation)
        local d, h, w = unpack(plan.grid)
        plan.shape = { input[1], d, h, w, kernel[1], kernel[2], kernel[3], plan.channels }
        return plan
    end,
    forward = { cpu = cpu.unfold, cuda = cuda.unfold },
    backward = function(g, node)
        local plan = node.plan
        return registry.call("fold3d", g, node.arguments[1]:shape(), plan.stride, plan.padding, plan.dilation)
    end,
}

registry.define{
    name = "fold3d", arity = 1, parameters = 4, internal = true,
    jvp = function(d, _, _, _, ...) return registry.call("fold3d", d[1], ...) end,
    shape = function(inputs, shape, stride, padding, dilation)
        local _, d, h, w, kd, kh, kw = unpack(inputs[1].shape)
        local plan = window_plan(shape, { kd, kh, kw }, stride, padding, dilation)
        plan.shape, plan.grid = shape, { d, h, w }
        return plan
    end,
    forward = { cpu = cpu.fold, cuda = cuda.fold },
    backward = function(g, node)
        local plan = node.plan
        return registry.call("unfold3d", g, plan.kernel, plan.stride, plan.padding, plan.dilation)
    end,
}

local function tracked_pool(forward)
    return function(output, plan, inputs)
        if plan.maximum then
            plan.winners = tensor.state(tensor.empty(plan.shape, output.buffer.device, "int64"))
        end
        forward(output, plan, inputs)
    end
end

local function define_pool(name, parameters, plan_for)
    local jvp
    if name == "pool3d" then
        jvp = function(d, _, _, input, kernel, stride, padding, dilation, maximum, ceil_mode, include_padding, divisor)
            if maximum then error("jvp is unavailable for max pooling", 0) end
            local tangent = d[1] or tensor.full_like(input, 0, "float32")
            return registry.call("pool3d", tangent, kernel, stride, padding, dilation, false, ceil_mode,
                include_padding, divisor)
        end
    elseif name == "adaptive_pool3d" then
        jvp = function(d, _, _, input, grid, maximum)
            if maximum then error("jvp is unavailable for max pooling", 0) end
            local tangent = d[1] or tensor.full_like(input, 0, "float32")
            return registry.call("adaptive_pool3d", tangent, grid, false)
        end
    end
    registry.define{
        name = name, arity = 1, parameters = parameters, internal = true, jvp = jvp,
        shape = function(inputs, ...)
            local input = inputs[1].shape
            assert(#input == 5 and input[2] > 0 and input[3] > 0 and input[4] > 0,
                "pooling expects [batch, depth, height, width, channels] with positive spatial extents")
            local plan = plan_for(input, ...)
            local d, h, w = unpack(plan.grid)
            plan.shape, plan.input_shape = { input[1], d, h, w, input[5] }, input
            return plan
        end,
        forward = { cpu = cpu.pool, cuda = cuda.pool },
        forward_tracked = { cpu = tracked_pool(cpu.pool), cuda = tracked_pool(cuda.pool) },
        backward = function(g, node)
            local device = g:device()
            local result = tensor.empty(node.plan.input_shape, device, "float32")
            local backend = device == "cuda" and cuda or cpu
            backend.pool_backward(tensor.state(result), node.plan, tensor.state(g))
            return result
        end,
    }
end

define_pool("pool3d", 8, function(input, kernel, stride, padding, dilation, maximum, ceil_mode, include_padding, divisor)
    local plan = window_plan(input, kernel, stride, padding, dilation, ceil_mode)
    plan.maximum, plan.include_padding, plan.divisor = maximum, include_padding, divisor
    return plan
end)

define_pool("adaptive_pool3d", 2, function(input, grid, maximum)
    local volume = { input[2], input[3], input[4] }
    for axis = 1, 3 do assert(volume[axis] * grid[axis] < 2^53, "adaptive pooling bounds exceed exact integer range") end
    return { volume = volume, channels = input[5], grid = grid, maximum = maximum, adaptive = true,
        dilation = { 1, 1, 1 } }
end)
