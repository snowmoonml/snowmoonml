-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local op = registry.call
local shape_ops = {}

local function resolve_axis(axis, rank, name)
    assert(type(axis) == "number" and axis % 1 == 0, name .. " must be an integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, name .. " is out of range")
    return axis
end

local function contiguous(input)
    local state = assert(tensor.state(input), "contiguous expects a tensor")
    if layout.is_contiguous(state) then return input end
    return op("clone", input, false)
end

function shape_ops.contiguous(input)
    return contiguous(input)
end

function shape_ops.flatten(input, start_axis, end_axis)
    local state = assert(tensor.state(input), "flatten expects a tensor")
    local rank = #state.shape
    if rank == 0 then
        return op("reshape", contiguous(input), { 1 })
    end
    start_axis = start_axis == nil and 1 or resolve_axis(start_axis, rank, "flatten start axis")
    end_axis = end_axis == nil and rank or resolve_axis(end_axis, rank, "flatten end axis")
    assert(start_axis <= end_axis, "flatten start axis cannot exceed end axis")
    local result = {}
    for axis = 1, start_axis - 1 do
        result[#result + 1] = state.shape[axis]
    end
    local extent = 1
    for axis = start_axis, end_axis do
        extent = extent * state.shape[axis]
    end
    result[#result + 1] = extent
    for axis = end_axis + 1, rank do
        result[#result + 1] = state.shape[axis]
    end
    if #result == rank and layout.same_shape(result, state.shape) then
        return input
    end
    return op("reshape", contiguous(input), result)
end

function shape_ops.narrow(input, axis, start, length)
    local state = assert(tensor.state(input), "narrow expects a tensor")
    local rank = #state.shape
    assert(rank >= 1, "narrow expects a tensor with at least one dimension")
    axis = resolve_axis(axis, rank, "narrow axis")
    local extent = state.shape[axis]
    assert(type(start) == "number" and start >= 1 and start < 2^53 and start % 1 == 0,
        "narrow start must be a positive exact integer")
    assert(type(length) == "number" and length >= 0 and length < 2^53 and length % 1 == 0,
        "narrow length must be a non-negative exact integer")
    assert(start <= extent + 1 and start + length - 1 <= extent,
        "narrow range exceeds input extent")
    return input:slice(axis, start, start + length - 1)
end

local function other_shape(value, name)
    local state = assert(tensor.state(value), name .. " expects tensors")
    return layout.copy(state.shape)
end

function shape_ops.view_as(input, other)
    assert(tensor.state(input), "view_as expects tensors")
    local shape = other_shape(other, "view_as")
    return op("reshape", contiguous(input), shape)
end

function shape_ops.reshape_as(input, other)
    assert(tensor.state(input), "reshape_as expects tensors")
    local shape = other_shape(other, "reshape_as")
    return op("reshape", contiguous(input), shape)
end

function shape_ops.expand_as(input, other)
    local state = assert(tensor.state(input), "expand_as expects tensors")
    local shape = other_shape(other, "expand_as")
    if layout.same_shape(state.shape, shape) then return input end
    return op("expand", input, shape)
end

function shape_ops.atleast_1d(input)
    local state = assert(tensor.state(input), "atleast_1d expects a tensor")
    if #state.shape >= 1 then return input end
    return op("reshape", input, { 1 })
end

function shape_ops.atleast_2d(input)
    local state = assert(tensor.state(input), "atleast_2d expects a tensor")
    local rank = #state.shape
    if rank >= 2 then return input end
    if rank == 1 then return op("reshape", input, { 1, state.shape[1] }) end
    return op("reshape", input, { 1, 1 })
end

function shape_ops.unflatten(input, axis, sizes)
    local state = assert(tensor.state(input), "unflatten expects a tensor")
    local rank = #state.shape
    axis = resolve_axis(axis, rank, "unflatten axis")
    assert(type(sizes) == "table", "unflatten sizes must be a dense array of positive integers")
    local count = 0
    for key in pairs(sizes) do
        assert(type(key) == "number" and key >= 1 and key <= #sizes and key % 1 == 0,
            "unflatten sizes must be a dense array of positive integers")
        count = count + 1
    end
    assert(count == #sizes and count > 0, "unflatten sizes must be a non-empty dense array")
    local product = 1
    for index = 1, count do
        local extent = sizes[index]
        assert(type(extent) == "number" and extent >= 1 and extent < 2^53 and extent % 1 == 0,
            "unflatten sizes entries must be positive exact integers")
        product = product * extent
        assert(product < 2^51, "unflatten sizes exceed tensor allocation range")
    end
    assert(product == state.shape[axis], "unflatten sizes must multiply to the selected axis extent")
    local shape = {}
    for dimension = 1, rank do
        if dimension == axis then
            for index = 1, count do shape[#shape + 1] = sizes[index] end
        else
            shape[#shape + 1] = state.shape[dimension]
        end
    end
    return op("reshape", contiguous(input), shape)
end

function shape_ops.atleast_3d(input)
    local state = assert(tensor.state(input), "atleast_3d expects a tensor")
    local rank = #state.shape
    if rank >= 3 then return input end
    if rank == 2 then return op("reshape", input, { state.shape[1], state.shape[2], 1 }) end
    if rank == 1 then return op("reshape", input, { 1, state.shape[1], 1 }) end
    return op("reshape", input, { 1, 1, 1 })
end

return shape_ops
