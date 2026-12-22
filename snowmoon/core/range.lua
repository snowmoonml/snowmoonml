-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local range = {}
local int64 = dtype.resolve("int64")

local function finite(value)
    return type(value) == "number" and value > -math.huge and value < math.huge
end

local function integer_value(value)
    assert(not finite(value) or value % 1 == 0, "fractional ranges require an explicit floating dtype")
    return ffi.cast("int64_t", int64.encode(value))
end

local function integer_range(first, stop, step, format)
    first, stop, step = integer_value(first), integer_value(stop), integer_value(step)
    local ascending = step > 0LL
    if (ascending and first >= stop) or (not ascending and first <= stop) then return 0 end

    -- Unsigned differences also cover intervals crossing zero and the most negative step.
    local start_bits, stop_bits = ffi.cast("uint64_t", first), ffi.cast("uint64_t", stop)
    local step_bits = ffi.cast("uint64_t", step)
    local distance = ascending and stop_bits - start_bits or start_bits - stop_bits
    local stride = ascending and step_bits or 0ULL - step_bits
    local length = (distance - 1ULL) / stride + 1ULL
    assert(length < 9007199254740992ULL, "range length exceeds exact integer range")

    local function value_at(index)
        return ffi.cast("int64_t", start_bits + ffi.cast("uint64_t", index) * step_bits)
    end
    local count = tonumber(length)
    local last = value_at(count - 1)
    local minimum, maximum = first, last
    if not ascending then minimum, maximum = last, first end
    if format.name == "int32" then
        assert(minimum >= -2147483648LL and maximum <= 2147483647LL,
            "range values exceed int32; use dtype 'int64'")
    end
    return count, value_at, minimum, maximum
end

local function floating_range(first, stop, step, format)
    assert(finite(first) and finite(stop) and finite(step), "floating ranges require finite Lua numbers")
    local ascending = step > 0
    if (ascending and first >= stop) or (not ascending and first <= stop) then return 0 end
    local span = stop - first
    local wide = math.abs(span) == math.huge
    local count = math.ceil(wide and (stop / step - first / step) or (span / step))
    assert(count < 2^53, "range length exceeds exact integer range")
    -- The quotient can round up. Exclude values at the bound before rounding to the output dtype.
    local function value_at(index)
        if index == 0 then return first end
        -- Scaling the addition keeps its intermediate values finite when the span overflows.
        if wide then return (first * 0.5 + (step * 0.5) * index) * 2 end
        return first + step * index
    end
    local function within(index)
        local value = value_at(index)
        return (ascending and value < stop) or (not ascending and value > stop)
    end
    if count > 0 and not within(count - 1) then
        local low, high = 0, count - 1
        while low < high do
            local middle = low + math.floor((high - low) / 2)
            if within(middle) then low = middle + 1 else high = middle end
        end
        count = low
    end
    return math.max(count, 1), function(index)
        return format.encode(value_at(index))
    end
end

function range.plan(first, stop, step, format)
    assert(step ~= 0, "range step must be nonzero")
    if format.integer then return integer_range(first, stop, step, format) end
    return floating_range(first, stop, step, format)
end

return range
