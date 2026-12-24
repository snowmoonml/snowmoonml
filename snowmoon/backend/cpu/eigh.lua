-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}

-- Cyclic Jacobi eigensolver for contiguous batched CPU matrices.
-- Returns false for non-finite inputs so the caller can use the generic
-- differentiable composition instead.
function cpu.run(input, values, vectors, batches, n, sweeps, tolerance)
    local source = input.buffer.data
    local source_offset = input.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then
                return false
            end
        end
    end
    local values_data = values.buffer.data
    local vectors_data = vectors.buffer.data
    local matrix, basis, spectral = {}, {}, {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            matrix[index + 1] = source[base + index]
            basis[index + 1] = 0
        end
        for index = 1, n do
            basis[(index - 1) * n + index] = 1
        end
        for _ = 1, sweeps do
            for p = 1, n - 1 do
                local p0 = p - 1
                for q = p + 1, n do
                    local q0 = q - 1
                    local apq = matrix[p0 * n + q0 + 1]
                    if apq ~= 0 then
                        local app = matrix[p0 * n + p0 + 1]
                        local aqq = matrix[q0 * n + q0 + 1]
                        local tau = (aqq - app) / (2 * apq)
                        local magnitude = math.abs(tau)
                        local sign = tau >= 0 and 1 or -1
                        local t = sign / (magnitude + math.sqrt(1 + tau * tau))
                        local c = 1 / math.sqrt(1 + t * t)
                        local s = t * c
                        -- Right-multiply by the rotation (column update).
                        for row = 0, n - 1 do
                            local row_base = row * n
                            local first, second = matrix[row_base + p0 + 1], matrix[row_base + q0 + 1]
                            matrix[row_base + p0 + 1] = c * first - s * second
                            matrix[row_base + q0 + 1] = s * first + c * second
                        end
                        -- Then left-multiply by its transpose (row update).
                        for column = 0, n - 1 do
                            local first, second = matrix[p0 * n + column + 1], matrix[q0 * n + column + 1]
                            matrix[p0 * n + column + 1] = c * first - s * second
                            matrix[q0 * n + column + 1] = s * first + c * second
                        end
                        for row = 0, n - 1 do
                            local row_base = row * n
                            local first, second = basis[row_base + p0 + 1], basis[row_base + q0 + 1]
                            basis[row_base + p0 + 1] = c * first - s * second
                            basis[row_base + q0 + 1] = s * first + c * second
                        end
                    end
                end
            end
            if tolerance ~= nil then
                local off_max, diagonal_max = 0, 0
                for row = 0, n - 1 do
                    local row_base = row * n
                    local diagonal = math.abs(matrix[row_base + row + 1])
                    if diagonal > diagonal_max then diagonal_max = diagonal end
                    for column = row + 1, n - 1 do
                        local value = math.abs(matrix[row_base + column + 1])
                        if value > off_max then off_max = value end
                    end
                end
                if off_max <= tolerance * math.max(1, diagonal_max) then break end
            end
        end
        for index = 1, n do
            spectral[index] = { matrix[(index - 1) * n + index], index }
        end
        table.sort(spectral, function(left, right)
            if left[1] == right[1] then return left[2] < right[2] end
            return left[1] < right[1]
        end)
        local value_base = batch * n
        local vector_base = batch * n * n
        for column = 1, n do
            local order = spectral[column][2] - 1
            values_data[value_base + column - 1] = spectral[column][1]
            for row = 0, n - 1 do
                vectors_data[vector_base + row * n + column - 1] = basis[row * n + order + 1]
            end
        end
    end
    return true
end

return cpu
