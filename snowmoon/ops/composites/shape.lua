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

return shape_ops
