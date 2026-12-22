-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

local function reduce(initial, combine)
    return function(output, plan, inputs)
        local input = inputs[1]
        local data, result = input.buffer.data, output.buffer.data
        for index = 0, output.count - 1 do
            local base = layout.offset(index, plan.shape, plan.output_strides, input.offset)
            local value = initial
            for item = 0, plan.reduction_count - 1 do
                local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
                value = combine(value, data[offset])
            end
            result[index] = value
        end
    end
end

local function mean(output, plan, inputs)
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local format = dtype.resolve(output.buffer.dtype)
    local convert = dtype.copy_converter(input.buffer.dtype, format.name)
    for index = 0, output.count - 1 do
        local base = layout.offset(index, plan.shape, plan.output_strides, input.offset)
        local total = 0
        for item = 0, plan.reduction_count - 1 do
            local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
            total = total + format.decode(convert(data[offset]))
        end
        result[index] = format.encode(total / plan.reduction_count)
    end
end

local function moments(data, decode, plan, base)
    if plan.reduction_count == 0 or plan.divisor <= 0 then return 0, 0 / 0 end
    local average, squares = 0, 0
    for item = 0, plan.reduction_count - 1 do
        local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
        local value = decode(data[offset])
        local delta = value - average
        average = average + delta / (item + 1)
        squares = squares + delta * (value - average)
    end
    local variance = squares / plan.divisor
    return average, plan.standard_deviation and math.sqrt(variance) or variance
end

local function statistics(output, plan, inputs)
    if output.count == 0 then return end
    local input, gradient = inputs[1], inputs[2]
    local data, result = input.buffer.data, output.buffer.data
    local decode = dtype.resolve(input.buffer.dtype).decode
    local encode = dtype.resolve(output.buffer.dtype).encode
    for slice = 0, (plan.slices or output.count) - 1 do
        local base = layout.offset(slice, plan.slice_shape, plan.output_strides, input.offset)
        local average, value = moments(data, decode, plan, base)
        if gradient then
            local seed = gradient.buffer.data[gradient.offset + slice]
            local scale = seed * 2 / plan.divisor
            if plan.divisor <= 0 then
                scale = 0 / 0
            elseif plan.standard_deviation then
                scale = value == 0 and 0 or seed / (plan.divisor * value)
            end
            local start = math.floor(slice / plan.inner) * plan.reduction_count * plan.inner + slice % plan.inner
            for item = 0, plan.reduction_count - 1 do
                local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
                result[start + item * plan.inner] = (decode(data[offset]) - average) * scale
            end
        else
            result[slice] = encode(value)
        end
    end
end

local function less(a, b) return a < b end
local function greater(a, b) return a > b end

local function extreme(output, plan, inputs)
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local decode = dtype.resolve(input.buffer.dtype).decode
    local compare = plan.minimum and less or greater
    for index = 0, output.count - 1 do
        local base = layout.offset(index, plan.shape, plan.output_strides, input.offset)
        local best, winner, winner_offset = decode(data[base]), 1, base
        for item = 1, plan.reduction_count - 1 do
            if best ~= best then break end
            local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
            local value = decode(data[offset])
            if value ~= value or compare(value, best) then
                best, winner, winner_offset = value, item + 1, offset
            end
        end
        result[index] = plan.indices and winner or data[winner_offset]
    end
end

local max_float = reduce(-math.huge, function(a, b) return (a ~= a or a >= b) and a or b end)

local function cumsum(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local format = dtype.resolve(input.buffer.dtype)
    local width, inner, stride = plan.reduction_count, plan.inner, plan.reduction_strides[1]
    local first, last, step = 0, width - 1, 1
    if plan.reverse then first, last, step = last, first, -1 end
    for slice = 0, plan.slices - 1 do
        local base = layout.offset(slice, plan.slice_shape, plan.output_strides, input.offset)
        local start = math.floor(slice / inner) * width * inner + slice % inner
        local total = format.integer and 0ULL or 0
        for item = first, last, step do
            total = total + format.decode(data[base + item * stride])
            result[start + item * inner] = format.integer and total or format.encode(total)
        end
    end
end

return {
    sum = reduce(0, function(a, b) return a + b end),
    max = function(output, plan, inputs)
        if inputs[1].buffer.dtype == "float32" then return max_float(output, plan, inputs) end
        return extreme(output, plan, inputs)
    end,
    mean = mean,
    cumsum = cumsum,
    statistics = statistics,
    extreme = extreme,
}
