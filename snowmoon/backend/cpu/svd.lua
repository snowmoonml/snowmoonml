-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}

local function rotation(alpha, beta, gamma)
    if gamma == 0 then return 1, 0 end
    local tau = (beta - alpha) / (2 * gamma)
    local magnitude = math.abs(tau)
    local sign = tau >= 0 and 1 or -1
    local t = sign / (magnitude + math.sqrt(1 + tau * tau))
    local c = 1 / math.sqrt(1 + t * t)
    return c, t * c
end

-- One-sided cyclic Jacobi SVD for contiguous batched CPU matrices.
-- The input is provided as original [..., M, N]; internal Jacobi runs on the
-- wider [max(M,N) x min(M,N)] orientation, matching the tensor composition.
function cpu.run(input, left, singular, right_transposed, batches, input_rows, input_columns, sweeps, tolerance)
    local source = input.buffer.data
    local source_offset = input.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        for index = 0, input_rows * input_columns - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local transposed = input_rows < input_columns
    local rows = transposed and input_columns or input_rows
    local columns = transposed and input_rows or input_columns
    local left_data, singular_data = left.buffer.data, singular.buffer.data
    local right_data = right_transposed.buffer.data
    local matrix, basis, spectral = {}, {}, {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        if not transposed then
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column + 1] = source[base + row * input_columns + column]
                end
            end
        else
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column + 1] = source[base + column * input_columns + row]
                end
            end
        end
        for index = 1, columns * columns do basis[index] = 0 end
        for index = 1, columns do basis[(index - 1) * columns + index] = 1 end
        for _ = 1, sweeps do
            for first = 1, columns - 1 do
                local first0 = first - 1
                for second = first + 1, columns do
                    local second0 = second - 1
                    local alpha, beta, gamma = 0, 0, 0
                    for row = 0, rows - 1 do
                        local row_base = row * columns
                        local a, b = matrix[row_base + first0 + 1], matrix[row_base + second0 + 1]
                        alpha = alpha + a * a
                        beta = beta + b * b
                        gamma = gamma + a * b
                    end
                    local c, s = rotation(alpha, beta, gamma)
                    if s ~= 0 then
                        for row = 0, rows - 1 do
                            local row_base = row * columns
                            local a, b = matrix[row_base + first0 + 1], matrix[row_base + second0 + 1]
                            matrix[row_base + first0 + 1] = c * a - s * b
                            matrix[row_base + second0 + 1] = s * a + c * b
                        end
                        for row = 0, columns - 1 do
                            local row_base = row * columns
                            local a, b = basis[row_base + first0 + 1], basis[row_base + second0 + 1]
                            basis[row_base + first0 + 1] = c * a - s * b
                            basis[row_base + second0 + 1] = s * a + c * b
                        end
                    end
                end
            end
            if tolerance ~= nil then
                local off_max, diagonal_max = 0, 0
                for first = 1, columns - 1 do
                    for second = first + 1, columns do
                        local dot = 0
                        for row = 0, rows - 1 do
                            local row_base = row * columns
                            dot = dot + matrix[row_base + first] * matrix[row_base + second]
                        end
                        dot = math.abs(dot)
                        if dot > off_max then off_max = dot end
                    end
                end
                for column = 1, columns do
                    local norm = 0
                    for row = 0, rows - 1 do
                        local value = matrix[row * columns + column]
                        norm = norm + value * value
                    end
                    if norm > diagonal_max then diagonal_max = norm end
                end
                if off_max <= tolerance * math.max(1, diagonal_max) then break end
            end
        end
        for column = 1, columns do
            local norm = 0
            for row = 0, rows - 1 do
                local value = matrix[row * columns + column]
                norm = norm + value * value
            end
            spectral[column] = { math.sqrt(norm), column }
        end
        table.sort(spectral, function(first, second)
            if first[1] == second[1] then return first[2] < second[2] end
            return first[1] > second[1]
        end)
        -- Reorder matrix columns and right singular vectors by descending singular value.
        local reordered_matrix, reordered_basis = {}, {}
        for column = 1, columns do
            local old = spectral[column][2]
            for row = 0, rows - 1 do
                reordered_matrix[row * columns + column] = matrix[row * columns + old]
            end
            for row = 0, columns - 1 do
                reordered_basis[row * columns + column] = basis[row * columns + old]
            end
        end
        matrix, basis = reordered_matrix, reordered_basis
        for column = 1, columns do singular_data[batch * columns + column - 1] = spectral[column][1] end
        -- Build left singular vectors, completing orthonormal columns for exact zeros.
        local left_vectors = {}
        for index = 1, rows * columns do left_vectors[index] = 0 end
        for column = 1, columns do
            local value = spectral[column][1]
            local column0 = column - 1
            if value ~= 0 then
                for row = 0, rows - 1 do
                    left_vectors[row * columns + column0 + 1] = matrix[row * columns + column0 + 1] / value
                end
            else
                local best_pick, best_norm = 0, -1
                for pivot = 0, rows - 1 do
                    local residual = 1
                    for previous = 0, column0 - 1 do
                        local component = left_vectors[pivot * columns + previous + 1]
                        residual = residual - component * component
                    end
                    if residual > best_norm then best_norm, best_pick = residual, pivot end
                end
                local norm = math.sqrt(math.max(best_norm, 0))
                if norm > 0 then
                    local inverse = 1 / norm
                    for row = 0, rows - 1 do
                        local component = row == best_pick and 1 or 0
                        for previous = 0, column0 - 1 do
                            local u = left_vectors[row * columns + previous + 1]
                            component = component - u * left_vectors[best_pick * columns + previous + 1]
                        end
                        left_vectors[row * columns + column0 + 1] = component * inverse
                    end
                end
            end
        end
        local left_base = batch * input_rows * columns
        if not transposed then
            for row = 0, input_rows - 1 do
                for column = 0, columns - 1 do
                    left_data[left_base + row * columns + column] = left_vectors[row * columns + column + 1]
                end
            end
            local right_base = batch * columns * input_columns
            for row = 0, columns - 1 do
                for column = 0, input_columns - 1 do
                    right_data[right_base + row * input_columns + column] = basis[column * columns + row + 1]
                end
            end
        else
            for row = 0, input_rows - 1 do
                for column = 0, columns - 1 do
                    left_data[left_base + row * columns + column] = basis[row * columns + column + 1]
                end
            end
            local right_base = batch * columns * input_columns
            for row = 0, columns - 1 do
                for column = 0, input_columns - 1 do
                    right_data[right_base + row * input_columns + column] = left_vectors[column * columns + row + 1]
                end
            end
        end
    end
    return true
end

return cpu
