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
    name = "unfold3d", arity = 1, parameters = 4, internal = true, bfloat16 = true, float64 = true, higher_order = true,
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
    name = "fold3d", arity = 1, parameters = 4, internal = true, float64 = true, higher_order = true,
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

local function winner_tensor(plan)
    local state = assert(plan.winners, "max pooling winners are unavailable")
    return tensor.alias(state, state.shape, state.strides, state.offset, state.count)
end

local function tracked_pool(forward)
    return function(output, plan, inputs)
        if plan.maximum then
            plan.winners = tensor.state(tensor.empty(plan.shape, output.buffer.device, "int64"))
        end
        forward(output, plan, inputs)
    end
end

local function pool_bounds(plan, index, axis)
    local size = plan.volume[axis]
    if plan.adaptive then
        return math.floor(index * size / plan.grid[axis]),
            math.floor(((index + 1) * size - 1) / plan.grid[axis])
    end
    local origin = index * plan.stride[axis] - plan.padding[axis]
    local dilation = plan.dilation[axis]
    local first = origin + math.max(0, math.ceil(-origin / dilation)) * dilation
    local last = origin + math.min(plan.kernel[axis] - 1,
        math.floor((size - 1 - origin) / dilation)) * dilation
    return first, last
end

local function axis_divisor(plan, index, axis)
    if plan.divisor then return axis == 1 and plan.divisor or 1 end
    local size = plan.volume[axis]
    if plan.adaptive then
        local first, last = pool_bounds(plan, index, axis)
        return last - first + 1
    end
    local pad = plan.include_padding and plan.padding[axis] or 0
    local start = index * plan.stride[axis] - plan.padding[axis]
    return math.min(size + pad, start + plan.kernel[axis]) - math.max(-pad, start)
end

local function axis_matrix(plan, axis, device, format)
    local size, grid = plan.volume[axis], plan.grid[axis]
    local values = {}
    for index = 0, grid - 1 do
        local factor = 1 / axis_divisor(plan, index, axis)
        local row = index * size
        for input = 0, size - 1 do values[row + input + 1] = 0 end
        if plan.adaptive then
            local first, last = pool_bounds(plan, index, axis)
            for input = first, last do values[row + input + 1] = factor end
        else
            local first, last = pool_bounds(plan, index, axis)
            if first <= last then
                for input = first, last, plan.dilation[axis] do
                    values[row + input + 1] = factor
                end
            end
        end
    end
    return tensor.new(values, { grid, size }, { dtype = format or "float32", device = device })
end

local function pool_higher_order(gradient, node)
    local plan = node.plan
    if plan.maximum then
        local winners = registry.call("cast", registry.call("add",
                registry.call("cast", winner_tensor(plan), "float64"), 1), "int64")
        local batch, depth, height, width, channels = unpack(plan.input_shape)
        local out_d, out_h, out_w = unpack(plan.grid)
        local indices = registry.call("reshape", winners, { batch, out_d * out_h * out_w, channels })
        local zeros = tensor.full({ batch, depth * height * width, channels }, 0,
            { device = gradient:device(), dtype = gradient:dtype() })
        local values = registry.call("reshape", gradient:contiguous(), { batch, out_d * out_h * out_w, channels })
        local scattered = registry.call("scatter_add", zeros, indices, values, 2)
        return registry.call("reshape", scattered, { batch, depth, height, width, channels })
    end
    local batch, depth, height, width, channels = unpack(plan.input_shape)
    local out_d, out_h, out_w = unpack(plan.grid)
    local device = gradient:device()
    local format = gradient:dtype()
    local d_matrix = axis_matrix(plan, 1, device, format):transpose(1, 2)
    local h_matrix = axis_matrix(plan, 2, device, format):transpose(1, 2)
    local w_matrix = axis_matrix(plan, 3, device, format):transpose(1, 2)
    local stage = gradient:contiguous():reshape({ batch * out_d * out_h, out_w, channels })
    stage = registry.call("matmul", w_matrix:expand({ batch * out_d * out_h, width, out_w }), stage)
    stage = stage:reshape({ batch, out_d, out_h, width, channels })
    stage = stage:reshape({ batch * out_d, out_h, width * channels })
    stage = registry.call("matmul", h_matrix:expand({ batch * out_d, height, out_h }), stage)
    stage = stage:reshape({ batch, out_d, height, width, channels })
    stage = stage:reshape({ batch, out_d, height * width * channels })
    stage = registry.call("matmul", d_matrix:expand({ batch, depth, out_d }), stage)
    return stage:reshape({ batch, depth, height, width, channels })
end

local function define_pool(name, parameters, plan_for)
    local jvp
    local function max_jvp(d, plan, input)
        local tangent = d[1] or tensor.full_like(input, 0, input:dtype())
        local winners = registry.call("cast", registry.call("add",
                registry.call("cast", winner_tensor(plan), "float64"), 1), "int64")
        local batch, depth, height, width, channels = unpack(plan.input_shape)
        local out_d, out_h, out_w = unpack(plan.grid)
        local indices = registry.call("reshape", winners, { batch, out_d * out_h * out_w, channels })
        local flat = registry.call("reshape", tangent:contiguous(), { batch, depth * height * width, channels })
        return registry.call("reshape", registry.call("gather", flat, indices, 2), plan.shape)
    end
    if name == "pool3d" then
        jvp = function(d, _, plan, input, kernel, stride, padding, dilation, maximum, ceil_mode, include_padding, divisor)
            if maximum then return max_jvp(d, plan, input) end
            local tangent = d[1] or tensor.full_like(input, 0, input:dtype())
            return registry.call("pool3d", tangent, kernel, stride, padding, dilation, false, ceil_mode,
                include_padding, divisor)
        end
    elseif name == "adaptive_pool3d" then
        jvp = function(d, _, plan, input, grid, maximum)
            if maximum then return max_jvp(d, plan, input) end
            local tangent = d[1] or tensor.full_like(input, 0, input:dtype())
            return registry.call("adaptive_pool3d", tangent, grid, false)
        end
    end
    registry.define{
        name = name, arity = 1, parameters = parameters, internal = true, float64 = true, jvp = jvp,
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
            local result = tensor.empty(node.plan.input_shape, device, g:dtype())
            local backend = device == "cuda" and cuda or cpu
            backend.pool_backward(tensor.state(result), node.plan, tensor.state(g))
            return result
        end,
        higher_order = pool_higher_order,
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
