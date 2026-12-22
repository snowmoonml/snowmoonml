-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

local nonzero = {}
local index_bytes = dtype.resolve("int64").bytes

local function compact(input, output, capacity)
    local shape, strides, data = input.shape, input.strides, input.buffer.data
    local rank = #shape
    local narrow = input.buffer.dtype == "bfloat16"
    local contiguous = layout.is_contiguous(input)
    local count = 0
    for index = 0, input.count - 1 do
        local position = contiguous and input.offset + index or layout.offset(index, shape, strides, input.offset)
        local value = data[position]
        -- Either signed zero is unselected, including BF16's raw sign bit.
        if narrow then value = bit.band(value, 0x7fff) end
        if value ~= 0 then
            if output and count < capacity then
                local remaining = index
                for axis = rank, 1, -1 do
                    output[count * rank + axis - 1] = remaining % shape[axis] + 1
                    remaining = math.floor(remaining / shape[axis])
                end
            end
            count = count + 1
        end
    end
    return count
end

function nonzero.count(input)
    return compact(input)
end

function nonzero.write(output, input)
    if output.count > 0 then compact(input, output.buffer.data, output.shape[1]) end
end

function nonzero.fixed(output, plan, inputs)
    local input, data = inputs[1], output.buffer.data
    local count = compact(input, data + 1, plan.capacity)
    data[0] = count
    local end_of_data = 1 + math.min(count, plan.capacity) * #input.shape
    if end_of_data < output.count then
        memory.zero(data + end_of_data, "cpu", (output.count - end_of_data) * index_bytes)
    end
end

return nonzero
