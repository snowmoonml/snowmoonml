-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}
local cpu_svd = require("snowmoon.backend.cpu.svd")
local tensor = require("snowmoon.core.tensor")

-- Direct SVD-backed pseudoinverse for contiguous batched CPU matrices.
function cpu.run(input, output, batches, input_rows, input_columns, relative, atol)
    local format = input.buffer.dtype
    local k = math.min(input_rows, input_columns)
    local left = tensor.empty({ batches, input_rows, k }, "cpu", format)
    local singular = tensor.empty({ batches, k }, "cpu", format)
    local right = tensor.empty({ batches, k, input_columns }, "cpu", format)
    local sweeps = math.min(12, math.max(4, k))
    if not cpu_svd.run(input, tensor.state(left), tensor.state(singular), tensor.state(right),
        batches, input_rows, input_columns, sweeps, nil) then
        return false
    end
    local left_data = tensor.state(left).buffer.data
    local singular_data = tensor.state(singular).buffer.data
    local right_data = tensor.state(right).buffer.data
    local out = output.buffer.data
    local out_offset = output.offset
    for batch = 0, batches - 1 do
        local largest = 0
        for index = 0, k - 1 do
            local value = singular_data[batch * k + index]
            if value > largest then largest = value end
        end
        local threshold = largest * relative
        if atol ~= nil and atol > threshold then threshold = atol end
        local left_base = batch * input_rows * k
        local right_base = batch * k * input_columns
        local output_base = out_offset + batch * input_columns * input_rows
        for column = 0, input_columns - 1 do
            for row = 0, input_rows - 1 do
                local total = 0
                for index = 0, k - 1 do
                    local value = singular_data[batch * k + index]
                    if value > threshold and value ~= 0 then
                        total = total + right_data[right_base + index * input_columns + column]
                            * left_data[left_base + row * k + index] / value
                    end
                end
                out[output_base + column * input_rows + row] = total
            end
        end
    end
    return true
end

return cpu
