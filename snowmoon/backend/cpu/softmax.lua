-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

return function(output, plan, inputs)
    local input = inputs[1]
    local data, result = input.buffer.data, output.buffer.data
    local width, step, stride = plan.width, plan.input_stride, plan.output_stride

    for row = 0, output.count / width - 1 do
        local source = layout.offset(row, plan.groups, plan.group_strides, input.offset)
        local target = math.floor(row / stride) * width * stride + row % stride
        local maximum = -math.huge
        for column = 0, width - 1 do
            local value = data[source + column * step]
            maximum = (maximum ~= maximum or maximum >= value) and maximum or value
        end

        local sum = 0
        for column = 0, width - 1 do
            local shift = dtype.scalar(data[source + column * step] - maximum)
            local index = target + column * stride
            result[index] = math.exp(shift)
            sum = sum + result[index]
        end
        local denominator = dtype.scalar(sum)
        for column = 0, width - 1 do
            local index = target + column * stride
            result[index] = result[index] / denominator
        end
    end
end
