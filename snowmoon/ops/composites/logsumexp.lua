-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local op = registry.call

-- Sum the maximum terms separately so FP32 addition preserves a small tail.
-- Subtracting the detached indicator keeps the derivative of every exp term.
local function shifted_log_sum(shifted, axis)
    local maximum_terms = shifted:eq(0)
    local count = maximum_terms:sum(axis, true)
    local tail = (shifted:exp() - maximum_terms):sum(axis, true)
    local no_max = count:eq(0)
    local safe_count = op("where", no_max, 1, count)
    local ordinary = op("where", no_max, tail, 1):log()
    local corrected = safe_count:log() + op("log1p", op("where", no_max, 0, tail) / safe_count)
    return op("where", no_max, ordinary, corrected)
end

local function normalize_axis(axis, rank)
    if type(axis) == "number" and axis == axis and axis < 0
        and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
    return layout.index(axis, rank, "dimension")
end

local function normalize_axes(axis, rank)
    if type(axis) == "table" then
        local result = {}
        local count = layout.dense_length(axis, "reduction axes")
        for index = 1, count do result[index] = normalize_axis(axis[index], rank) end
        return result
    end
    if axis ~= nil then return normalize_axis(axis, rank) end
end

local function logsumexp(value, axis, keepdim)
    local input = assert(tensor.state(value), "logsumexp expects a tensor")
    axis = normalize_axes(axis, #input.shape)
    local kind = input.buffer.dtype
    assert(kind == "float32" or kind == "float64" or kind == "bfloat16",
        "logsumexp expects float32, float64, or bfloat16")
    local plan = reduction(input, axis, keepdim)
    if kind == "bfloat16" then value = value:cast("float32") end
    if plan.axes and #plan.axes == 0 then return value end
    if input.count == 0 then return value:sum(axis, keepdim) - math.huge end

    local maximum = value:detach():max(axis, true)
    local shift = op("where", maximum:isfinite(), maximum, 0)
    local result = shifted_log_sum(value - shift, axis) + shift
    if keepdim then return result end
    return result:reshape(plan.shape)
end

return { apply = logsumexp, shifted_log_sum = shifted_log_sum }
