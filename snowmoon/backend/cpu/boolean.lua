local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

local boolean = {}
local decode_bfloat16 = dtype.resolve("bfloat16").decode
local predicates = {
    isfinite = function(value) return value > -math.huge and value < math.huge end,
    isnan = function(value) return value ~= value end,
    isinf = function(value) return value == math.huge or value == -math.huge end,
}

function boolean.predicate(name)
    local test = predicates[name]
    return function(output, _, inputs)
        local input = inputs[1]
        local format = input.buffer.dtype
        local floating = format == "float32" or format == "bfloat16"
        for i = 0, output.count - 1 do
            local valid
            if floating then
                local raw = input.buffer.data[layout.offset(i, input.shape, input.strides, input.offset)]
                valid = test(format == "bfloat16" and decode_bfloat16(raw) or raw)
            else
                valid = name == "isfinite"
            end
            output.buffer.data[i] = valid and 1 or 0
        end
    end
end

function boolean.reduce(all)
    return function(output, plan, inputs)
        local input = inputs[1]
        local narrow = input.buffer.dtype == "bfloat16"
        for i = 0, output.count - 1 do
            local base = layout.offset(i, plan.shape, plan.output_strides, input.offset)
            local answer = all
            for item = 0, plan.reduction_count - 1 do
                local raw = input.buffer.data[layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)]
                answer = (narrow and decode_bfloat16(raw) or raw) ~= 0
                if answer ~= all then break end
            end
            output.buffer.data[i] = answer and 1 or 0
        end
    end
end

return boolean
