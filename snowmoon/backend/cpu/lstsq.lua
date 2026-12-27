-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local lapack = require("snowmoon.backend.cpu.lapack")

local cpu = {}

local function finite(data, offset, count)
    for index = 0, count - 1 do
        local value = data[offset + index]
        if value ~= value or value == math.huge or value == -math.huge then return false end
    end
    return true
end

-- Direct full-rank QR least squares for contiguous batched CPU matrices with
-- rows >= columns. Near-rank-deficient, non-finite, wide, and transform inputs
-- return false so linalg.lstsq falls back to its SVD/pinv composition.
function cpu.run(input, rhs, solution, batches, rows, columns, width, refine, batch_map)
    assert(rows >= columns, "cpu least squares requires rows >= columns")
    if lapack.lstsq(input, rhs, solution, batches, rows, columns, width, refine, batch_map) then
        return true
    end
    local source = input.buffer.data
    local source_offset = input.offset
    local rhs_data = rhs.buffer.data
    local rhs_offset = rhs.offset
    local out = solution.buffer.data
    local out_offset = solution.offset
    for batch = 0, batches - 1 do
        if not finite(source, source_offset + batch * rows * columns, rows * columns) then return false end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not finite(rhs_data, rhs_offset + rhs_batch * rows * width, rows * width) then return false end
    end
    local rank_floor = input.buffer.dtype == "float32" and 1e-3 or 1e-7
    local a, b, v, x = {}, {}, {}, {}
    refine = refine or 0
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * rows * columns
        for index = 1, rows * columns do a[index] = source[matrix_base + index - 1] end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = rhs_offset + rhs_batch * rows * width
        for index = 1, rows * width do b[index] = rhs_data[rhs_base + index - 1] end
        local reflectors = {}
        for step = 0, columns - 1 do
            local diagonal_index = step * columns + step + 1
            local norm_squared = 0
            for row = step, rows - 1 do
                local value = a[row * columns + step + 1]
                norm_squared = norm_squared + value * value
            end
            local norm = math.sqrt(norm_squared)
            if norm == 0 or norm ~= norm or norm == math.huge then return false end
            local diagonal = a[diagonal_index]
            local sign = diagonal >= 0 and 1 or -1
            local alpha = -sign * norm
            local vector_norm_squared = 0
            for row = step, rows - 1 do
                local value = row == step and (diagonal - alpha) or a[row * columns + step + 1]
                v[row + 1] = value
                vector_norm_squared = vector_norm_squared + value * value
            end
            if vector_norm_squared > 0 then
                local inverse = 1 / math.sqrt(vector_norm_squared)
                local stored = {}
                for row = 0, rows - 1 do stored[row + 1] = 0 end
                for row = step, rows - 1 do
                    v[row + 1] = v[row + 1] * inverse
                    stored[row + 1] = v[row + 1]
                end
                reflectors[step] = stored
                for column = step, columns - 1 do
                    local projection = 0
                    for row = step, rows - 1 do projection = projection + v[row + 1] * a[row * columns + column + 1] end
                    local twice = 2 * projection
                    for row = step, rows - 1 do
                        local index = row * columns + column + 1
                        a[index] = a[index] - twice * v[row + 1]
                    end
                end
                for column = 0, width - 1 do
                    local projection = 0
                    for row = step, rows - 1 do projection = projection + v[row + 1] * b[row * width + column + 1] end
                    local twice = 2 * projection
                    for row = step, rows - 1 do
                        local index = row * width + column + 1
                        b[index] = b[index] - twice * v[row + 1]
                    end
                end
            end
        end
        local largest, smallest = 0, math.huge
        for step = 0, columns - 1 do
            local value = math.abs(a[step * columns + step + 1])
            if value > largest then largest = value end
            if value < smallest then smallest = value end
        end
        if largest == 0 or smallest ~= smallest or smallest <= largest * rank_floor then return false end
        for column = 0, width - 1 do
            for row = columns - 1, 0, -1 do
                local value = b[row * width + column + 1]
                for next_column = row + 1, columns - 1 do
                    value = value - a[row * columns + next_column + 1] * x[next_column * width + column + 1]
                end
                local solved = value / a[row * columns + row + 1]
                if solved ~= solved or solved == math.huge or solved == -math.huge then return false end
                x[row * width + column + 1] = solved
            end
        end
        if refine > 0 then
            local function apply_qt(values)
                local result = {}
                for index = 1, rows do result[index] = values[index] end
                for step = 0, columns - 1 do
                    local stored = reflectors[step]
                    if stored then
                        local projection = 0
                        for row = step, rows - 1 do projection = projection + stored[row + 1] * result[row + 1] end
                        local twice = 2 * projection
                        for row = step, rows - 1 do result[row + 1] = result[row + 1] - twice * stored[row + 1] end
                    end
                end
                return result
            end
            local matrix_base = source_offset + batch * rows * columns
            for _ = 1, refine do
                for column = 0, width - 1 do
                    local residual = {}
                    for row = 0, rows - 1 do
                        local predicted = 0
                        for k = 0, columns - 1 do
                            predicted = predicted + source[matrix_base + row * columns + k] * x[k * width + column + 1]
                        end
                        residual[row + 1] = rhs_data[rhs_base + row * width + column] - predicted
                    end
                    local transformed = apply_qt(residual)
                    local correction = {}
                    for row = columns - 1, 0, -1 do
                        local value = transformed[row + 1]
                        for next_column = row + 1, columns - 1 do
                            value = value - a[row * columns + next_column + 1] * correction[next_column + 1]
                        end
                        local solved = value / a[row * columns + row + 1]
                        if solved ~= solved or solved == math.huge or solved == -math.huge then return false end
                        correction[row + 1] = solved
                    end
                    for row = 0, columns - 1 do
                        local index = row * width + column + 1
                        x[index] = x[index] + correction[row + 1]
                    end
                end
            end
        end
        local output_base = out_offset + batch * columns * width
        for index = 1, columns * width do out[output_base + index - 1] = x[index] end
    end
    return true
end

return cpu
