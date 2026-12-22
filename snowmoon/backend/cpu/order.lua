-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local decode = dtype.resolve(input.buffer.dtype).decode
    if input.buffer.dtype == "bool" then decode = tonumber end
    local source, destination = input.buffer.data, output.buffer.data
    local positions, values = {}, {}
    local function before(a, b)
        local x, y = values[a], values[b]
        if x ~= x then return y ~= y and a < b end
        if y ~= y then return true end
        if x == y then return a < b end
        if plan.descending then return x > y end
        return x < y
    end
    for row = 0, plan.rows - 1 do
        local base = layout.offset(row, plan.outer_shape, plan.outer_strides, input.offset)
        for column = 1, plan.width do
            values[column] = decode(source[base + (column - 1) * plan.input_stride])
            positions[column] = column
        end
        table.sort(positions, before)
        local stride = plan.output_stride
        local start = math.floor(row / stride) * plan.selected * stride + row % stride
        for column = 0, plan.selected - 1 do destination[start + column * stride] = positions[column + 1] end
    end
end
