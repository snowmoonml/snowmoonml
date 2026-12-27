-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local lapack = require("snowmoon.backend.cpu.lapack")

local cpu = {}

-- Householder QR for contiguous batched CPU matrices.
function cpu.run(input, orthogonal, upper, batches, rows, columns, complete)
    if lapack.qr(input, orthogonal, upper, batches, rows, columns, complete) then return true end
    local source = input.buffer.data
    local source_offset = input.offset
    local width = rows * columns
    for batch = 0, batches - 1 do
        local base = source_offset + batch * width
        for index = 0, width - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local steps = math.min(rows, columns)
    local q_columns = complete and rows or steps
    local r_rows = complete and rows or steps
    local q_data, r_data = orthogonal.buffer.data, upper.buffer.data
    local matrix, q = {}, {}
    local vector = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * width
        for row = 0, rows - 1 do
            for column = 0, columns - 1 do
                matrix[row * columns + column + 1] = source[base + row * columns + column]
            end
        end
        for index = 1, rows * rows do q[index] = 0 end
        for index = 1, rows do q[(index - 1) * rows + index] = 1 end
        for step = 0, steps - 1 do
            local norm_squared = 0
            for row = step, rows - 1 do
                local value = matrix[row * columns + step + 1]
                norm_squared = norm_squared + value * value
            end
            local norm = math.sqrt(norm_squared)
            if norm > 0 then
                local diagonal = matrix[step * columns + step + 1]
                local sign = diagonal >= 0 and 1 or -1
                local alpha = -sign * norm
                for row = 0, rows - 1 do vector[row + 1] = 0 end
                vector[step + 1] = diagonal - alpha
                for row = step + 1, rows - 1 do
                    vector[row + 1] = matrix[row * columns + step + 1]
                end
                local vector_norm_squared = 0
                for row = step, rows - 1 do
                    local value = vector[row + 1]
                    vector_norm_squared = vector_norm_squared + value * value
                end
                if vector_norm_squared > 0 then
                    local inverse = 1 / math.sqrt(vector_norm_squared)
                    for row = step, rows - 1 do vector[row + 1] = vector[row + 1] * inverse end
                    for column = step, columns - 1 do
                        local projection = 0
                        for row = step, rows - 1 do
                            projection = projection + vector[row + 1] * matrix[row * columns + column + 1]
                        end
                        local twice = 2 * projection
                        for row = step, rows - 1 do
                            matrix[row * columns + column + 1] =
                                matrix[row * columns + column + 1] - twice * vector[row + 1]
                        end
                    end
                    local projected = {}
                    for row = 0, rows - 1 do
                        local projection = 0
                        for column = step, rows - 1 do
                            projection = projection + q[row * rows + column + 1] * vector[column + 1]
                        end
                        projected[row + 1] = 2 * projection
                    end
                    for row = 0, rows - 1 do
                        local twice = projected[row + 1]
                        for column = step, rows - 1 do
                            q[row * rows + column + 1] = q[row * rows + column + 1] - twice * vector[column + 1]
                        end
                    end
                end
            end
        end
        local q_base = batch * rows * q_columns
        for row = 0, rows - 1 do
            for column = 0, q_columns - 1 do
                q_data[q_base + row * q_columns + column] = q[row * rows + column + 1]
            end
        end
        local r_base = batch * r_rows * columns
        for row = 0, r_rows - 1 do
            for column = 0, columns - 1 do
                r_data[r_base + row * columns + column] = row > column and 0 or matrix[row * columns + column + 1]
            end
        end
    end
    return true
end

return cpu
