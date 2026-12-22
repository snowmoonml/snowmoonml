-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

local boolean = {}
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
        local floating = dtype.is_floating(format)
        local decode = floating and dtype.resolve(format).decode
        for i = 0, output.count - 1 do
            local valid
            if floating then
                local raw = input.buffer.data[layout.offset(i, input.shape, input.strides, input.offset)]
                valid = test(decode(raw))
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
        local format = input.buffer.dtype
        local decode = dtype.is_narrow_float(format) and dtype.resolve(format).decode
        for i = 0, output.count - 1 do
            local base = layout.offset(i, plan.shape, plan.output_strides, input.offset)
            local answer = all
            for item = 0, plan.reduction_count - 1 do
                local raw = input.buffer.data[layout.offset(item, plan.reduction_shape, plan.reduction_strides, base)]
                answer = (decode and decode(raw) or raw) ~= 0
                if answer ~= all then break end
            end
            output.buffer.data[i] = answer and 1 or 0
        end
    end
end

return boolean
