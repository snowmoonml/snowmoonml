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

return {
    sum = reduce(0, function(a, b) return a + b end),
    max = reduce(-math.huge, function(a, b) return (a ~= a or a >= b) and a or b end),
}
