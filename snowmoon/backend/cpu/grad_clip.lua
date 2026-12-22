-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")

local clip = {}

function clip.sum_squares(input)
    local data = input.buffer.data
    local total = 0
    if layout.is_contiguous(input) then
        for index = input.offset, input.offset + input.count - 1 do
            local value = data[index]
            total = total + value * value
        end
    else
        for index = 0, input.count - 1 do
            local value = data[layout.offset(index, input.shape, input.strides, input.offset)]
            total = total + value * value
        end
    end
    return total
end

function clip.scale(input, output, factor)
    local source, destination = input.buffer.data, output.buffer.data
    if layout.is_contiguous(input) then
        for index = 0, input.count - 1 do
            destination[output.offset + index] = source[input.offset + index] * factor
        end
    else
        local inplace = input == output
        for index = 0, input.count - 1 do
            local offset = layout.offset(index, input.shape, input.strides, input.offset)
            destination[inplace and offset or index] = source[offset] * factor
        end
    end
end

return clip
