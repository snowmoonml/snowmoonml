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

local function argmax(output, plan, inputs)
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local decode = dtype.resolve(input.buffer.dtype).decode
    for index = 0, output.count - 1 do
        local base = layout.offset(index, plan.shape, plan.output_strides, input.offset)
        local best, winner = decode(data[base]), 1
        for item = 1, plan.reduction_count - 1 do
            if best ~= best then break end
            local offset = layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)
            local value = decode(data[offset])
            if value ~= value or value > best then best, winner = value, item + 1 end
        end
        result[index] = winner
    end
end

return {
    sum = reduce(0, function(a, b) return a + b end),
    max = reduce(-math.huge, function(a, b) return (a ~= a or a >= b) and a or b end),
    mean = mean,
    statistics = statistics,
    argmax = argmax,
}
