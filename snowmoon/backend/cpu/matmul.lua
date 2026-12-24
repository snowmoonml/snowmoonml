-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local dtype = require("snowmoon.core.dtype")
local openblas = require("snowmoon.backend.cpu.openblas")

local function dot_floating(a, b, row, column, inner, left_stride, right_stride)
    local value = 0
    for k = 0, inner - 1 do
        value = value + a[row + k * left_stride] * b[column + k * right_stride]
    end
    return value
end

local round = dtype.scalar
local function dot_narrow(a, b, row, column, inner, left_stride, right_stride, decode)
    local value = 0
    for k = 0, inner - 1 do
        local left = decode(a[row + k * left_stride])
        local right = decode(b[column + k * right_stride])
        value = round(value + round(left * right))
    end
    return value
end

return function(output, plan, inputs)
    if output.count == 0 then
        return
    end
    local left, right = inputs[1], inputs[2]
    local narrow = dtype.is_narrow_float(left.buffer.dtype)
    if not narrow and openblas and openblas.matmul(output, plan, left, right) then
        return
    end
    local dot = narrow and dot_narrow or dot_floating
    local decode = narrow and dtype.resolve(left.buffer.dtype).decode
    local a, b, result = left.buffer.data, right.buffer.data, output.buffer.data
    local inner, left_stride, right_stride = plan.inner, plan.left_inner_stride, plan.right_inner_stride
    local index = 0
    for batch = 0, plan.batches - 1 do
        local base_a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local base_b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        for row = 0, plan.rows - 1 do
            local row_offset = base_a + row * plan.left_row_stride
            for column = 0, plan.columns - 1 do
                local column_offset = base_b + column * plan.right_column_stride
                result[index] = dot(a, b, row_offset, column_offset, inner, left_stride, right_stride, decode)
                index = index + 1
            end
        end
    end
end
