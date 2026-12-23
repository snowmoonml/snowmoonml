-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local op = registry.call
local comparisons = {}

local function nonfloating(value)
    local state = tensor.state(value)
    return state ~= nil and (state.buffer.dtype == "bool" or dtype.is_integer(state.buffer.dtype))
end

local function cast_operand(value, state, target)
    if state == nil then
        if type(value) == "boolean" then return value and 1 or 0 end
        return value
    end
    local format = state.buffer.dtype
    if format == "bool" or dtype.is_integer(format) then
        return registry.call("cast", value, target)
    end
    return value
end

local function operands(left, right)
    local left_state, right_state = tensor.state(left), tensor.state(right)
    if not (nonfloating(left) or nonfloating(right) or type(left) == "boolean" or type(right) == "boolean") then
        return left, right
    end
    local target
    if left_state and dtype.is_floating(left_state.buffer.dtype) then target = left_state.buffer.dtype end
    if right_state and dtype.is_floating(right_state.buffer.dtype) then target = right_state.buffer.dtype end
    if target == nil then
        local device = (left_state and left_state.buffer.device) or (right_state and right_state.buffer.device) or "cpu"
        target = (device == "cpu" or device == "cuda") and "float64" or "float32"
    end
    return cast_operand(left, left_state, target), cast_operand(right, right_state, target)
end

function comparisons.eq(left, right)
    left, right = operands(left, right)
    return op("eq", left, right)
end

function comparisons.lt(left, right)
    left, right = operands(left, right)
    return op("lt", left, right)
end

function comparisons.le(left, right)
    left, right = operands(left, right)
    return op("le", left, right)
end

function comparisons.gt(left, right)
    left, right = operands(left, right)
    return op("lt", right, left)
end

function comparisons.ge(left, right)
    left, right = operands(left, right)
    return op("le", right, left)
end

function comparisons.ne(left, right)
    left, right = operands(left, right)
    return op("sub", 1, op("eq", left, right))
end

return comparisons
