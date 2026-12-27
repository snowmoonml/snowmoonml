-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local broadcast = require("snowmoon.ops.broadcast")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function alias(input, plan)
    return tensor.alias(input, plan.shape, plan.strides, plan.offset, plan.count)
end

local function register(name, parameters, shape, backward, accumulate_gradient, higher_order)
    registry.define{
        name = name,
        arity = 1,
        parameters = parameters,
        shape = shape,
        backward = backward,
        jvp = function(d, _, _, _, ...)
            if name == "reshape" then return gradients.reshape(d[1], ...) end
            return registry.call(name, d[1], ...)
        end,
        higher_order = higher_order or true,
        accumulate_gradient = accumulate_gradient,
        forward = { cpu = alias, cuda = alias, metal = alias, rocm = alias },
        view = true,
        bfloat16 = true, float16 = true, float64 = true,
        integer = true,
        boolean = true,
    }
end

register("reshape", 1, function(inputs, shape)
    local input = inputs[1]
    layout.dense_length(shape, "shape")
    shape = layout.copy(shape)
    local strides, count = layout.contiguous(shape)
    assert(count == input.count, "reshape must preserve the element count")
    assert(layout.is_contiguous(input), "reshape requires contiguous storage")
    return { shape = shape, strides = strides, offset = input.offset, count = count }
end, function(g, node)
    return gradients.reshape(g, node.arguments[1]:shape())
end)

local function normalize_axis(axis, rank)
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        return rank + axis + 1
    end
    return axis
end

local function permutation(input, axes)
    local rank = #input.shape
    assert(layout.dense_length(axes, "axes") == rank, "permute needs one axis per dimension")
    local normalized = {}
    for index = 1, rank do normalized[index] = normalize_axis(axes[index], rank) end
    axes = normalized
    local shape, strides, inverse = {}, {}, {}
    for index, axis in ipairs(axes) do
        layout.index(axis, rank, "dimension")
        assert(not inverse[axis], "permute axes must be unique")
        inverse[axis] = index
        shape[index], strides[index] = input.shape[axis], input.strides[axis]
    end
    return { shape = shape, strides = strides, offset = input.offset, count = input.count, inverse = inverse }
end

local function undo_permutation(g, node)
    return g:permute(node.plan.inverse)
end

register("permute", 1, function(inputs, axes)
    return permutation(inputs[1], axes)
end, undo_permutation)

register("transpose", 2, function(inputs, first, second)
    local input = inputs[1]
    local rank = #input.shape
    first, second = normalize_axis(first, rank), normalize_axis(second, rank)
    layout.index(first, rank, "dimension")
    layout.index(second, rank, "dimension")
    local axes = {}
    for axis = 1, rank do
        axes[axis] = axis
    end
    axes[first], axes[second] = second, first
    return permutation(input, axes)
end, undo_permutation)

local function add_selected_gradient(g, node, destination)
    local result = destination or tensor.full_like(node.arguments[1], 0, g:dtype())
    registry.add_gradient_slice(result:select(node.plan.axis, node.plan.index), g)
    return result
end

local function pad_axis(g, target, axis, first)
    local widths = {}
    for i = 1, #target do widths[2 * i - 1], widths[2 * i] = 0, 0 end
    widths[2 * axis - 1] = first - 1
    widths[2 * axis] = target[axis] - (first - 1) - g:shape()[axis]
    return registry.call("pad", g, widths, 0)
end

local function selected_higher(g, node)
    local axis = node.plan.axis
    local expanded = registry.call("stack_axis", g, axis)
    return pad_axis(expanded, node.arguments[1]:shape(), axis, node.plan.index)
end

register("select", 2, function(inputs, axis, index)
    local input = inputs[1]
    axis = normalize_axis(axis, #input.shape)
    layout.index(axis, #input.shape, "dimension")
    local extent = input.shape[axis]
    index = normalize_axis(index, extent)
    layout.index(index, extent, "index")
    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    table.remove(shape, axis)
    table.remove(strides, axis)
    local offset = input.offset + (index - 1) * input.strides[axis]
    return { shape = shape, strides = strides, offset = offset, count = input.count / extent, axis = axis, index = index }
end, function(g, node)
    return add_selected_gradient(g, node)
end, add_selected_gradient, selected_higher)

local function sliced_higher(g, node)
    local plan, input = node.plan, node.arguments[1]
    if g:numel() == 0 then return tensor.full_like(input, 0, g:dtype()) end
    if plan.step == 1 then return pad_axis(g, input:shape(), plan.axis, plan.first) end
    local shape, coordinates = g:shape(), {}
    for axis = 1, #shape do coordinates[axis] = 1 end
    coordinates[plan.axis] = shape[plan.axis]
    local indices = tensor.arange(plan.first, plan.last + 1, plan.step, { device = g:device() })
    indices = indices:reshape(coordinates):expand(shape)
    return registry.call("scatter_add", tensor.full_like(input, 0, g:dtype()), indices, g, plan.axis)
end

register("slice", 4, function(inputs, axis, first, last, step)
    local input = inputs[1]
    axis = normalize_axis(axis, #input.shape)
    layout.index(axis, #input.shape, "dimension")
    local extent = input.shape[axis]
    first = first == nil and 1 or first
    last = last == nil and extent or last
    step = step == nil and 1 or step
    layout.index(first, extent + 1, "first index")
    assert(type(last) == "number" and last >= 0 and last <= extent and last % 1 == 0,
        "last index out of range")
    layout.index(step, 2^53 - 1, "slice step")

    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    shape[axis] = math.max(0, math.floor((last - first) / step) + 1)
    if shape[axis] > 1 then
        strides[axis] = strides[axis] * step
    end
    local _, count = layout.contiguous(shape)
    local offset = count == 0 and input.offset or input.offset + (first - 1) * input.strides[axis]
    return { shape = shape, strides = strides, offset = offset, count = count, axis = axis,
        first = first, last = last, step = step }
end, function(g, node)
    local result = tensor.full_like(node.arguments[1], 0, g:dtype())
    local plan = node.plan
    result:slice(plan.axis, plan.first, plan.last, plan.step):add_(g)
    return result
end, nil, sliced_higher)

register("expand", 1, function(inputs, shape)
    local input = inputs[1]
    layout.dense_length(shape, "shape")
    shape = layout.copy(shape)
    local _, count = layout.contiguous(shape)
    local strides = broadcast.to(input, shape)
    return { shape = shape, strides = strides, offset = input.offset, count = count }
end, function(g) return g end)

register("squeeze", 1, function(inputs, axis)
    local input = inputs[1]
    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    if axis == nil then
        for dimension = #shape, 1, -1 do
            if shape[dimension] == 1 then
                table.remove(shape, dimension)
                table.remove(strides, dimension)
            end
        end
    else
        assert(type(axis) == "number" and axis % 1 == 0, "squeeze axis must be an integer")
        if axis < 0 then axis = #shape + axis + 1 end
        assert(axis >= 1 and axis <= #shape, "dimension out of range")
        if shape[axis] == 1 then
            table.remove(shape, axis)
            table.remove(strides, axis)
        end
    end
    return { shape = shape, strides = strides, offset = input.offset, count = input.count }
end, function(g, node)
    return gradients.reshape(g, node.arguments[1]:shape())
end)

register("unsqueeze", 1, function(inputs, axis)
    local input = inputs[1]
    local rank = #input.shape
    assert(type(axis) == "number" and axis % 1 == 0, "unsqueeze axis must be an integer")
    if axis < 0 then axis = rank + 2 + axis end
    assert(axis >= 1 and axis <= rank + 1, "unsqueeze axis is out of range")
    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    table.insert(shape, axis, 1)
    table.insert(strides, axis, 1)
    return { shape = shape, strides = strides, offset = input.offset, count = input.count }
end, function(g, node)
    return gradients.reshape(g, node.arguments[1]:shape())
end)
