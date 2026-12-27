-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}
local cpu_eigh = require("snowmoon.backend.cpu.eigh")
local lapack = require("snowmoon.backend.cpu.lapack")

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
local function jacobi_run(input, left, singular, right_transposed, batches, input_rows, input_columns, sweeps, tolerance)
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
        local zero_threshold = (input.buffer.dtype == "float32" and 1e-6 or 1e-12) * spectral[1][1]
        for column = 1, columns do
            if spectral[column][1] <= zero_threshold then spectral[column][1] = 0 end
        end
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


-- Large well-conditioned matrices use a Gram eigen solve (reusing the direct
-- Householder/QL eigen backend) for O(n^3) scaling; rank-deficient, poorly
-- conditioned, small, and non-finite cases retain one-sided cyclic Jacobi.
local function gram_run(input, left, singular, right_transposed, batches, input_rows, input_columns, sweeps)
    local source = input.buffer.data
    local source_offset = input.offset
    local transposed = input_rows < input_columns
    local rows = transposed and input_columns or input_rows
    local columns = transposed and input_rows or input_columns
    local left_data, singular_data = left.buffer.data, singular.buffer.data
    local right_data = right_transposed.buffer.data
    local ratio_limit = input.buffer.dtype == "float32" and 1e-5 or 1e-11
    local matrix = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        if not transposed then
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column] = source[base + row * input_columns + column]
                end
            end
        else
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column] = source[base + column * input_columns + row]
                end
            end
        end
        local gram = {}
        for first = 0, columns - 1 do
            for second = 0, first do
                local sum = 0
                for row = 0, rows - 1 do
                    local row_base = row * columns
                    sum = sum + matrix[row_base + first] * matrix[row_base + second]
                end
                gram[first * columns + second] = sum
                gram[second * columns + first] = sum
            end
        end
        local eigenvalues, order = cpu_eigh.symmetric(gram, columns, sweeps, 1e-15)
        if not eigenvalues then return false end
        local largest, smallest = eigenvalues[columns], eigenvalues[1]
        if largest <= 0 or smallest <= largest * ratio_limit then return false end
        local pairs_data = {}
        for output = 1, columns do
            local eigen_column = order[columns - output + 1]
            local vector = {}
            for component = 1, columns do
                vector[component] = gram[(component - 1) * columns + eigen_column]
            end
            local transformed = {}
            local norm_squared = 0
            for row = 1, rows do
                local base_row = (row - 1) * columns
                local sum = 0
                for component = 1, columns do sum = sum + matrix[base_row + component - 1] * vector[component] end
                transformed[row] = sum
                norm_squared = norm_squared + sum * sum
            end
            if norm_squared <= 0 then return false end
            pairs_data[#pairs_data + 1] = { norm_squared, vector, transformed, output }
        end
        table.sort(pairs_data, function(first, second)
            if first[1] == second[1] then return first[4] < second[4] end
            return first[1] > second[1]
        end)
        local vectors, left_vectors = {}, {}
        for output = 1, columns do
            local entry = pairs_data[output]
            local singular_value = math.sqrt(entry[1])
            singular_data[batch * columns + output - 1] = singular_value
            local vector, transformed = {}, {}
            for component = 1, columns do vector[component] = entry[2][component] end
            for row = 1, rows do transformed[row] = entry[3][row] / singular_value end
            vectors[output], left_vectors[output] = vector, transformed
        end
        local left_base = batch * input_rows * columns
        if not transposed then
            for row = 0, input_rows - 1 do
                for column = 0, columns - 1 do
                    left_data[left_base + row * columns + column] = left_vectors[column + 1][row + 1]
                end
            end
            local right_base = batch * columns * input_columns
            for column = 0, columns - 1 do
                for component = 0, columns - 1 do
                    right_data[right_base + column * input_columns + component] = vectors[column + 1][component + 1]
                end
            end
        else
            for component = 0, input_rows - 1 do
                for column = 0, columns - 1 do
                    left_data[left_base + component * columns + column] = vectors[column + 1][component + 1]
                end
            end
            local right_base = batch * columns * input_columns
            for row = 0, columns - 1 do
                for component = 0, input_columns - 1 do
                    right_data[right_base + row * input_columns + component] = left_vectors[row + 1][component + 1]
                end
            end
        end
    end
    return true
end

local function jacobi_values(input, singular, batches, input_rows, input_columns, sweeps, tolerance, scales)
    local source, source_offset = input.buffer.data, input.offset
    local transposed = input_rows < input_columns
    local rows = transposed and input_columns or input_rows
    local columns = transposed and input_rows or input_columns
    local singular_data, singular_offset = singular.buffer.data, singular.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        local scale = scales[batch + 1]
        local matrix = {}
        if not transposed then
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column + 1] = source[base + row * input_columns + column] / scale
                end
            end
        else
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column + 1] = source[base + column * input_columns + row] / scale
                end
            end
        end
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
                if off_max <= math.max((tolerance / scale) / scale, tolerance * diagonal_max) then break end
            end
        end
        local spectral = {}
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
        local zero_threshold = (input.buffer.dtype == "float32" and 1e-6 or 1e-12) * spectral[1][1]
        local value_base = singular_offset + batch * columns
        for column = 1, columns do
            local value = spectral[column][1]
            if value <= zero_threshold then value = 0 end
            singular_data[value_base + column - 1] = value * scale
        end
    end
end

local function gram_values(input, singular, batches, input_rows, input_columns, sweeps, scales)
    local source, source_offset = input.buffer.data, input.offset
    local transposed = input_rows < input_columns
    local rows = transposed and input_columns or input_rows
    local columns = transposed and input_rows or input_columns
    local singular_data, singular_offset = singular.buffer.data, singular.offset
    local ratio_limit = input.buffer.dtype == "float32" and 1e-5 or 1e-11
    local matrix = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        local scale = scales[batch + 1]
        if not transposed then
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column] = source[base + row * input_columns + column] / scale
                end
            end
        else
            for row = 0, rows - 1 do
                for column = 0, columns - 1 do
                    matrix[row * columns + column] = source[base + column * input_columns + row] / scale
                end
            end
        end
        local gram = {}
        for first = 0, columns - 1 do
            for second = 0, first do
                local sum = 0
                for row = 0, rows - 1 do
                    local row_base = row * columns
                    sum = sum + matrix[row_base + first] * matrix[row_base + second]
                end
                gram[first * columns + second] = sum
                gram[second * columns + first] = sum
            end
        end
        local eigenvalues = cpu_eigh.symmetric_values(gram, columns, sweeps, 1e-15)
        if not eigenvalues then return false end
        local largest, smallest = eigenvalues[columns], eigenvalues[1]
        if largest <= 0 or smallest <= largest * ratio_limit then return false end
        local value_base = singular_offset + batch * columns
        for output = 1, columns do
            singular_data[value_base + output - 1] = math.sqrt(eigenvalues[columns - output + 1]) * scale
        end
    end
    return true
end

function cpu.values(input, singular, batches, input_rows, input_columns, sweeps, tolerance)
    if lapack.svd_values(input, singular, batches, input_rows, input_columns, sweeps, tolerance) then
        return true
    end
    local source, source_offset = input.buffer.data, input.offset
    local scales = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        local scale = 0
        for index = 0, input_rows * input_columns - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
            scale = math.max(scale, math.abs(value))
        end
        scales[batch + 1] = scale == 0 and 1 or scale
    end
    local columns = math.min(input_rows, input_columns)
    if columns > 8 and gram_values(input, singular, batches, input_rows, input_columns, sweeps, scales) then
        return true
    end
    jacobi_values(input, singular, batches, input_rows, input_columns, sweeps, tolerance, scales)
    return true
end

function cpu.run(input, left, singular, right_transposed, batches, input_rows, input_columns, sweeps, tolerance)
    if lapack.svd(input, left, singular, right_transposed, batches, input_rows, input_columns,
        sweeps, tolerance) then
        return true
    end
    local source = input.buffer.data
    local source_offset = input.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * input_rows * input_columns
        for index = 0, input_rows * input_columns - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local columns = math.min(input_rows, input_columns)
    if columns > 8 and gram_run(input, left, singular, right_transposed, batches,
        input_rows, input_columns, sweeps) then
        return true
    end
    return jacobi_run(input, left, singular, right_transposed, batches,
        input_rows, input_columns, sweeps, tolerance)
end

return cpu
