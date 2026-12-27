-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local lapack = require("snowmoon.backend.cpu.lapack")

local cpu = {}
local scalar_type = ffi.typeof("float[1]")

function cpu.run(input, output, batches, n, name)
    if lapack.cholesky(input, output, batches, n, name) then return true end
    local source = input.buffer.data
    local source_offset = input.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local destination = output.buffer.data
    local destination_offset = output.offset
    local narrow = input.buffer.dtype == "float32"
    local scratch = narrow and scalar_type() or nil
    local function rounded(value)
        if not scratch then return value end
        scratch[0] = value
        return scratch[0]
    end
    local lower = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 1, n * n do lower[index] = 0 end
        for column = 0, n - 1 do
            local diagonal = source[base + column * n + column]
            for previous = 0, column - 1 do
                local value = lower[column * n + previous + 1]
                diagonal = rounded(rounded(diagonal) - rounded(value * value))
            end
            assert(diagonal > 0, name .. " requires a positive-definite matrix")
            local root = rounded(math.sqrt(diagonal))
            lower[column * n + column + 1] = root
            for row = column + 1, n - 1 do
                local value = source[base + row * n + column]
                for previous = 0, column - 1 do
                    value = rounded(rounded(value) - rounded(lower[row * n + previous + 1]
                        * lower[column * n + previous + 1]))
                end
                lower[row * n + column + 1] = rounded(value / root)
            end
        end
        local out_base = destination_offset + batch * n * n
        for index = 0, n * n - 1 do destination[out_base + index] = lower[index + 1] end
    end
    return true
end


-- Direct inverse of a triangular Cholesky factor on CPU. Returns false for
-- non-finite or zero diagonals so the composition path handles fallback/errors.
function cpu.inverse(input, output, batches, n, upper)
    local accelerated = lapack.cholesky_inverse(input, output, batches, n, upper)
    if accelerated == true then return true end
    if accelerated == false then return false end
    local source = input.buffer.data
    local source_offset = input.offset
    local destination = output.buffer.data
    local destination_offset = output.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        local factor = {}
        for index = 1, n * n do factor[index] = source[base + index - 1] end
        local inverse = {}
        for index = 1, n * n do inverse[index] = 0 end
        for column = 1, n do
            local diagonal = factor[(column - 1) * n + column]
            if diagonal == 0 or diagonal ~= diagonal or diagonal == math.huge or diagonal == -math.huge then
                return false
            end
            local x = {}
            for row = 1, n do x[row] = 0 end
            x[column] = 1 / diagonal
            if not upper then
                for row = column + 1, n do
                    local sum = 0
                    for k = column, row - 1 do sum = sum + factor[(row - 1) * n + k] * x[k] end
                    local pivot = factor[(row - 1) * n + row]
                    if pivot == 0 or pivot ~= pivot or pivot == math.huge or pivot == -math.huge then return false end
                    x[row] = -sum / pivot
                end
            else
                for row = column - 1, 1, -1 do
                    local sum = 0
                    for k = row + 1, column do sum = sum + factor[(row - 1) * n + k] * x[k] end
                    local pivot = factor[(row - 1) * n + row]
                    if pivot == 0 or pivot ~= pivot or pivot == math.huge or pivot == -math.huge then return false end
                    x[row] = -sum / pivot
                end
            end
            for row = 1, n do inverse[(row - 1) * n + column] = x[row] end
        end
        local result = {}
        for row = 1, n do
            for column = 1, n do
                local sum = 0
                if not upper then
                    for k = 1, n do sum = sum + inverse[(k - 1) * n + row] * inverse[(k - 1) * n + column] end
                else
                    for k = 1, n do sum = sum + inverse[(row - 1) * n + k] * inverse[(column - 1) * n + k] end
                end
                result[(row - 1) * n + column] = sum
            end
        end
        local output_base = destination_offset + batch * n * n
        for index = 1, n * n do destination[output_base + index - 1] = result[index] end
    end
    return true
end

-- Solve A X = B from the Cholesky factor of A. The right-hand sides have
-- batch x n x width layout (width 1 for vectors). Returns false for non-finite
-- inputs or a non-positive pivot so the composition path can fall back.
function cpu.solve(matrix, rhs, solution, batches, n, width, refine, batch_map)
    local accelerated = lapack.cholesky_solve(matrix, rhs, solution, batches, n, width, batch_map, refine)
    if accelerated == true then return true end
    if accelerated == false then return false end
    local source = matrix.buffer.data
    local source_offset = matrix.offset
    local right = rhs.buffer.data
    local right_offset = rhs.offset
    local destination = solution.buffer.data
    local destination_offset = solution.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local narrow = matrix.buffer.dtype == "float32"
    local scratch = narrow and scalar_type() or nil
    local function rounded(value)
        if not scratch then return value end
        scratch[0] = value
        return scratch[0]
    end
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        local factor = {}
        for index = 1, n * n do factor[index] = 0 end
        for column = 0, n - 1 do
            local diagonal = source[base + column * n + column]
            for previous = 0, column - 1 do
                local value = factor[column * n + previous + 1]
                diagonal = rounded(rounded(diagonal) - rounded(value * value))
            end
            if diagonal ~= diagonal or diagonal == math.huge or diagonal == -math.huge
                or diagonal <= 0 then
                return false
            end
            local root = rounded(math.sqrt(diagonal))
            factor[column * n + column + 1] = root
            for row = column + 1, n - 1 do
                local value = source[base + row * n + column]
                for previous = 0, column - 1 do
                    value = rounded(rounded(value) - rounded(
                        factor[row * n + previous + 1] * factor[column * n + previous + 1]))
                end
                factor[row * n + column + 1] = rounded(value / root)
            end
        end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = right_offset + rhs_batch * n * width
        local out_base = destination_offset + batch * n * width
        refine = refine or 0
        local function solve_column(values)
            local intermediate, result = {}, {}
            for row = 1, n do
                local sum = values[row]
                for k = 1, row - 1 do
                    sum = sum - factor[(row - 1) * n + k] * intermediate[k]
                end
                intermediate[row] = sum / factor[(row - 1) * n + row]
            end
            for row = n, 1, -1 do
                local sum = intermediate[row]
                for k = row + 1, n do
                    sum = sum - factor[(k - 1) * n + row] * result[k]
                end
                result[row] = sum / factor[(row - 1) * n + row]
            end
            return result
        end
        for column = 1, width do
            local b = {}
            for row = 1, n do b[row] = right[rhs_base + (row - 1) * width + column - 1] end
            local result = solve_column(b)
            for _ = 1, refine do
                local residual = {}
                for row = 1, n do
                    local sum = 0
                    for k = 1, n do
                        sum = sum + source[base + (row - 1) * n + k - 1] * result[k]
                    end
                    residual[row] = b[row] - sum
                end
                local correction = solve_column(residual)
                for row = 1, n do result[row] = result[row] + correction[row] end
            end
            for row = 1, n do
                local value = result[row]
                if value ~= value or value == math.huge or value == -math.huge then return false end
                destination[out_base + (row - 1) * width + column - 1] = value
            end
        end
    end
    return true
end

return cpu
