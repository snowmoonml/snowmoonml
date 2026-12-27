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

local function eliminate(matrix, rhs, output, batches, n, width, name, inverse, determinant_only)
    local source = matrix.buffer.data
    local source_offset = matrix.offset
    local rhs_data = rhs and rhs.buffer.data
    local rhs_offset = rhs and rhs.offset
    local out = output.buffer.data
    local out_offset = output.offset
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * n * n
        if not finite(source, matrix_base, n * n) then return false end
        if not determinant_only and not inverse then
            local rhs_base = rhs_offset + batch * n * width
            if not finite(rhs_data, rhs_base, n * width) then return false end
        end
    end
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * n * n
        local a = {}
        for index = 1, n * n do a[index] = source[matrix_base + index - 1] end
        local b
        if not determinant_only then
            b = {}
            if inverse then
                for row = 0, n - 1 do
                    for column = 0, width - 1 do
                        b[row * width + column + 1] = row == column and 1 or 0
                    end
                end
            else
                local rhs_base = rhs_offset + batch * n * width
                for index = 1, n * width do b[index] = rhs_data[rhs_base + index - 1] end
            end
        end
        local determinant, sign = 1, 1
        for column = 0, n - 1 do
            local pivot_row = column
            local best = math.abs(a[column * n + column + 1])
            for row = column + 1, n - 1 do
                local value = math.abs(a[row * n + column + 1])
                if value > best then best, pivot_row = value, row end
            end
            if determinant_only then
                if pivot_row ~= column then
                    for c = 0, n - 1 do
                        local left, right = column * n + c + 1, pivot_row * n + c + 1
                        a[left], a[right] = a[right], a[left]
                    end
                    sign = -sign
                end
                local pivot = a[column * n + column + 1]
                determinant = determinant * pivot
                local safe = pivot == 0 and 1 or pivot
                for c = 0, n - 1 do a[column * n + c + 1] = a[column * n + c + 1] / safe end
                for row = 0, n - 1 do
                    if row ~= column then
                        local factor = a[row * n + column + 1]
                        if factor ~= 0 then
                            for c = 0, n - 1 do
                                a[row * n + c + 1] = a[row * n + c + 1] - factor * a[column * n + c + 1]
                            end
                        end
                    end
                end
            else
                if best == 0 then error(name .. " matrix is singular", 0) end
                if pivot_row ~= column then
                    for c = 0, n - 1 do
                        local left, right = column * n + c + 1, pivot_row * n + c + 1
                        a[left], a[right] = a[right], a[left]
                    end
                    for c = 0, width - 1 do
                        local left, right = column * width + c + 1, pivot_row * width + c + 1
                        b[left], b[right] = b[right], b[left]
                    end
                end
                local pivot = a[column * n + column + 1]
                for c = 0, n - 1 do a[column * n + c + 1] = a[column * n + c + 1] / pivot end
                for c = 0, width - 1 do b[column * width + c + 1] = b[column * width + c + 1] / pivot end
                for row = 0, n - 1 do
                    if row ~= column then
                        local factor = a[row * n + column + 1]
                        if factor ~= 0 then
                            for c = 0, n - 1 do
                                a[row * n + c + 1] = a[row * n + c + 1] - factor * a[column * n + c + 1]
                            end
                            for c = 0, width - 1 do
                                b[row * width + c + 1] = b[row * width + c + 1] - factor * b[column * width + c + 1]
                            end
                        end
                    end
                end
            end
        end
        if determinant_only then
            out[out_offset + batch] = determinant * sign
        else
            local output_base = out_offset + batch * n * width
            for row = 0, n - 1 do
                for column = 0, width - 1 do
                    out[output_base + row * width + column] = b[row * width + column + 1]
                end
            end
        end
    end
    return true
end

function cpu.triangular(matrix, rhs, output, batches, n, width, name, upper, unit, batch_map)
    local accelerated = lapack.triangular(matrix, rhs, output, batches, n, width, name, upper, unit, batch_map)
    if accelerated then return true end
    local source = matrix.buffer.data
    local source_offset = matrix.offset
    local rhs_data = rhs.buffer.data
    local rhs_offset = rhs.offset
    local destination = output.buffer.data
    local output_offset = output.offset
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * n * n
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = rhs_offset + rhs_batch * n * width
        if not finite(source, matrix_base, n * n) then return false end
        if not finite(rhs_data, rhs_base, n * width) then return false end
        local a, b = {}, {}
        for index = 1, n * n do a[index] = source[matrix_base + index - 1] end
        for index = 1, n * width do b[index] = rhs_data[rhs_base + index - 1] end
        local x = {}
        for column = 0, width - 1 do
            if upper then
                for row = n - 1, 0, -1 do
                    local sum = b[row * width + column + 1]
                    for other = row + 1, n - 1 do
                        sum = sum - a[row * n + other + 1] * x[other * width + column + 1]
                    end
                    local diagonal = unit and 1 or a[row * n + row + 1]
                    if diagonal == 0 then error(name .. " matrix is singular", 0) end
                    x[row * width + column + 1] = sum / diagonal
                end
            else
                for row = 0, n - 1 do
                    local sum = b[row * width + column + 1]
                    for other = 0, row - 1 do
                        sum = sum - a[row * n + other + 1] * x[other * width + column + 1]
                    end
                    local diagonal = unit and 1 or a[row * n + row + 1]
                    if diagonal == 0 then error(name .. " matrix is singular", 0) end
                    x[row * width + column + 1] = sum / diagonal
                end
            end
        end
        local output_base = output_offset + batch * n * width
        for index = 1, n * width do destination[output_base + index - 1] = x[index] end
    end
    return true
end

-- Solve X * T = B (row-wise forward/back substitution) for contiguous CPU
-- matrices. The right-hand side has batch-major layout [..., rows, n].
function cpu.triangular_right(matrix, rhs, output, batches, n, rows, name, upper, unit, batch_map)
    local accelerated = lapack.triangular_right(matrix, rhs, output, batches, n, rows, name, upper, unit, batch_map)
    if accelerated then return true end
    local source, source_offset = matrix.buffer.data, matrix.offset
    local rhs_data, rhs_offset = rhs.buffer.data, rhs.offset
    local destination, output_offset = output.buffer.data, output.offset
    local width = rows * n
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * n * n
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = rhs_offset + rhs_batch * width
        if not finite(source, matrix_base, n * n) then return false end
        if not finite(rhs_data, rhs_base, width) then return false end
        local a = {}
        for index = 1, n * n do a[index] = source[matrix_base + index - 1] end
        local output_base = output_offset + batch * width
        for row = 0, rows - 1 do
            local b, x = {}, {}
            for column = 1, n do b[column] = rhs_data[rhs_base + row * n + column - 1] end
            if upper then
                for column = 1, n do
                    local sum = b[column]
                    for other = 1, column - 1 do
                        sum = sum - x[other] * a[(other - 1) * n + column]
                    end
                    local diagonal = unit and 1 or a[(column - 1) * n + column]
                    if diagonal == 0 then error(name .. " matrix is singular", 0) end
                    x[column] = sum / diagonal
                end
            else
                for column = n, 1, -1 do
                    local sum = b[column]
                    for other = column + 1, n do
                        sum = sum - x[other] * a[(other - 1) * n + column]
                    end
                    local diagonal = unit and 1 or a[(column - 1) * n + column]
                    if diagonal == 0 then error(name .. " matrix is singular", 0) end
                    x[column] = sum / diagonal
                end
            end
            for column = 1, n do
                destination[output_base + row * n + column - 1] = x[column]
            end
        end
    end
    return true
end

function cpu.slogdet(matrix, sign_output, log_output, batches, n)
    local accelerated = lapack.slogdet(matrix, sign_output, log_output, batches, n)
    if accelerated then return true end
    local source = matrix.buffer.data
    local source_offset = matrix.offset
    local signs, logs = sign_output.buffer.data, log_output.buffer.data
    local sign_offset, log_offset = sign_output.offset, log_output.offset
    for batch = 0, batches - 1 do
        local matrix_base = source_offset + batch * n * n
        if not finite(source, matrix_base, n * n) then return false end
        local a = {}
        for index = 1, n * n do a[index] = source[matrix_base + index - 1] end
        local sign, logabs, singular = 1, 0, false
        for column = 0, n - 1 do
            local pivot_row, best = column, math.abs(a[column * n + column + 1])
            for row = column + 1, n - 1 do
                local value = math.abs(a[row * n + column + 1])
                if value > best then best, pivot_row = value, row end
            end
            if best == 0 then
                singular = true
                break
            end
            if pivot_row ~= column then
                for c = 0, n - 1 do
                    local left, right = column * n + c + 1, pivot_row * n + c + 1
                    a[left], a[right] = a[right], a[left]
                end
                sign = -sign
            end
            local pivot = a[column * n + column + 1]
            if pivot < 0 then sign = -sign end
            logabs = logabs + math.log(math.abs(pivot))
            for row = column + 1, n - 1 do
                local factor = a[row * n + column + 1] / pivot
                if factor ~= 0 then
                    for c = column + 1, n - 1 do
                        a[row * n + c + 1] = a[row * n + c + 1] - factor * a[column * n + c + 1]
                    end
                end
            end
        end
        if singular then
            signs[sign_offset + batch] = 0
            logs[log_offset + batch] = -math.huge
        else
            signs[sign_offset + batch] = sign
            logs[log_offset + batch] = logabs
        end
    end
    return true
end

function cpu.solve(matrix, rhs, output, batches, n, width, name)
    local accelerated = lapack.solve(matrix, rhs, output, batches, n, width, nil, name)
    if accelerated then return true end
    return eliminate(matrix, rhs, output, batches, n, width, name, false, false)
end

function cpu.inverse(matrix, output, batches, n, name)
    local accelerated = lapack.inverse(matrix, output, batches, n, name)
    if accelerated then return true end
    return eliminate(matrix, nil, output, batches, n, n, name, true, false)
end

function cpu.det(matrix, output, batches, n)
    local accelerated = lapack.det(matrix, output, batches, n)
    if accelerated then return true end
    return eliminate(matrix, nil, output, batches, n, 1, nil, false, true)
end

function cpu.lu(matrix, permutation, lower, upper, batches, rows, columns)
    local accelerated = lapack.lu(matrix, permutation, lower, upper, batches, rows, columns)
    if accelerated == true then return true end
    if accelerated == false then error("linalg.lu matrix is singular", 0) end
    local source = matrix.buffer.data
    local source_offset = matrix.offset
    local p_data, l_data, u_data = permutation.buffer.data, lower.buffer.data, upper.buffer.data
    local p_offset, l_offset, u_offset = permutation.offset, lower.offset, upper.offset
    local width = rows * columns
    local k = math.min(rows, columns)
    for batch = 0, batches - 1 do
        local base = source_offset + batch * width
        if not finite(source, base, width) then return false end
        local a = {}
        for index = 1, width do a[index] = source[base + index - 1] end
        local perm = {}
        for row = 1, rows do perm[row] = row end
        for column = 0, k - 1 do
            local pivot_row = column
            local best = math.abs(a[column * columns + column + 1])
            for row = column + 1, rows - 1 do
                local value = math.abs(a[row * columns + column + 1])
                if value > best then best, pivot_row = value, row end
            end
            if best == 0 then error("linalg.lu matrix is singular", 0) end
            if pivot_row ~= column then
                for c = 0, columns - 1 do
                    local left, right = column * columns + c + 1, pivot_row * columns + c + 1
                    a[left], a[right] = a[right], a[left]
                end
                perm[column + 1], perm[pivot_row + 1] = perm[pivot_row + 1], perm[column + 1]
            end
            local pivot = a[column * columns + column + 1]
            for row = column + 1, rows - 1 do
                local factor = a[row * columns + column + 1] / pivot
                a[row * columns + column + 1] = factor
                if factor ~= 0 then
                    for c = column + 1, columns - 1 do
                        a[row * columns + c + 1] = a[row * columns + c + 1]
                            - factor * a[column * columns + c + 1]
                    end
                end
            end
        end
        local p_base = p_offset + batch * rows * rows
        for index = 0, rows * rows - 1 do p_data[p_base + index] = 0 end
        for row = 1, rows do
            p_data[p_base + (perm[row] - 1) * rows + row - 1] = 1
        end
        local l_base = l_offset + batch * rows * k
        for row = 1, rows do
            for column = 1, k do
                local value
                if row == column then value = 1
                elseif row > column then value = a[(row - 1) * columns + column]
                else value = 0 end
                l_data[l_base + (row - 1) * k + column - 1] = value
            end
        end
        local u_base = u_offset + batch * k * columns
        for row = 1, k do
            for column = 1, columns do
                local value = column >= row and a[(row - 1) * columns + column] or 0
                u_data[u_base + (row - 1) * columns + column - 1] = value
            end
        end
    end
    return true
end

local function factorize(source, base, n, name)
    local a = {}
    for index = 1, n * n do
        local value = source[base + index - 1]
        if value ~= value or value == math.huge or value == -math.huge then return nil end
        a[index] = value
    end
    local perm = {}
    for row = 1, n do perm[row] = row end
    for column = 0, n - 1 do
        local pivot_row, best = column, math.abs(a[column * n + column + 1])
        for row = column + 1, n - 1 do
            local value = math.abs(a[row * n + column + 1])
            if value > best then best, pivot_row = value, row end
        end
        if best == 0 then error(name .. " matrix is singular", 0) end
        if pivot_row ~= column then
            for c = 0, n - 1 do
                local left, right = column * n + c + 1, pivot_row * n + c + 1
                a[left], a[right] = a[right], a[left]
            end
            perm[column + 1], perm[pivot_row + 1] = perm[pivot_row + 1], perm[column + 1]
        end
        local pivot = a[column * n + column + 1]
        for row = column + 1, n - 1 do
            local factor = a[row * n + column + 1] / pivot
            a[row * n + column + 1] = factor
            if factor ~= 0 then
                for c = column + 1, n - 1 do
                    a[row * n + c + 1] = a[row * n + c + 1] - factor * a[column * n + c + 1]
                end
            end
        end
    end
    return a, perm
end

local function substitute(a, perm, n, rhs, result)
    local work = {}
    for row = 1, n do work[row] = rhs[perm[row]] end
    for row = 1, n do
        local sum = work[row]
        for k = 1, row - 1 do sum = sum - a[(row - 1) * n + k] * work[k] end
        work[row] = sum
    end
    for row = n, 1, -1 do
        local sum = work[row]
        for k = row + 1, n do sum = sum - a[(row - 1) * n + k] * result[k] end
        result[row] = sum / a[(row - 1) * n + row]
    end
end

-- Direct LU solve with optional iterative refinement reusing one factorization.
function cpu.solve_refined(matrix, rhs, output, batches, n, width, name, refine, batch_map)
    if (refine == nil or refine == 0) and lapack.solve(matrix, rhs, output, batches, n, width, batch_map, name) then
        return true
    end
    local source, source_offset = matrix.buffer.data, matrix.offset
    local right, right_offset = rhs.buffer.data, rhs.offset
    local destination, output_offset = output.buffer.data, output.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = right_offset + rhs_batch * n * width
        if not finite(right, rhs_base, n * width) then return false end
        local a, perm = factorize(source, base, n, name)
        if not a then return false end
        local out_base = output_offset + batch * n * width
        for column = 0, width - 1 do
            local b = {}
            for row = 1, n do b[row] = right[rhs_base + (row - 1) * width + column] end
            local x = {}
            substitute(a, perm, n, b, x)
            for _ = 1, refine do
                local residual, correction = {}, {}
                for row = 1, n do
                    local sum = 0
                    for k = 1, n do
                        sum = sum + source[base + (row - 1) * n + k - 1] * x[k]
                    end
                    residual[row] = b[row] - sum
                end
                substitute(a, perm, n, residual, correction)
                for row = 1, n do x[row] = x[row] + correction[row] end
            end
            for row = 1, n do
                destination[out_base + (row - 1) * width + column] = x[row]
            end
        end
    end
    return true
end

function cpu.lu_solve(permutation, lower, upper, rhs, output, batches, n, width, transpose, batch_map)
    local accelerated = lapack.lu_solve(permutation, lower, upper, rhs, output, batches, n, width, transpose, batch_map)
    if accelerated == true then return true end
    if accelerated == false then return false end
    local p_data, p_offset = permutation.buffer.data, permutation.offset
    local l_data, l_offset = lower.buffer.data, lower.offset
    local u_data, u_offset = upper.buffer.data, upper.offset
    local right, right_offset = rhs.buffer.data, rhs.offset
    local destination, output_offset = output.buffer.data, output.offset
    for batch = 0, batches - 1 do
        local p_base = p_offset + batch * n * n
        local l_base = l_offset + batch * n * n
        local u_base = u_offset + batch * n * n
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local rhs_base = right_offset + rhs_batch * n * width
        if not finite(p_data, p_base, n * n) or not finite(l_data, l_base, n * n)
            or not finite(u_data, u_base, n * n) or not finite(right, rhs_base, n * width) then
            return false
        end
        local p, l, u = {}, {}, {}
        for index = 1, n * n do
            p[index], l[index], u[index] = p_data[p_base + index - 1], l_data[l_base + index - 1],
                u_data[u_base + index - 1]
        end
        local out_base = output_offset + batch * n * width
        for column = 0, width - 1 do
            local b = {}
            for row = 1, n do b[row] = right[rhs_base + (row - 1) * width + column] end
            local result = {}
            if transpose then
                local y, z = {}, {}
                for row = 1, n do
                    local sum = b[row]
                    for k = 1, row - 1 do sum = sum - u[(k - 1) * n + row] * y[k] end
                    local diagonal = u[(row - 1) * n + row]
                    if diagonal == 0 then return false end
                    y[row] = sum / diagonal
                end
                for row = n, 1, -1 do
                    local sum = y[row]
                    for k = row + 1, n do sum = sum - l[(k - 1) * n + row] * z[k] end
                    z[row] = sum
                end
                for row = 1, n do
                    local sum = 0
                    for k = 1, n do sum = sum + p[(row - 1) * n + k] * z[k] end
                    result[row] = sum
                end
            else
                local y, w = {}, {}
                for row = 1, n do
                    local sum = 0
                    for k = 1, n do sum = sum + p[(k - 1) * n + row] * b[k] end
                    y[row] = sum
                end
                for row = 1, n do
                    local sum = y[row]
                    for k = 1, row - 1 do sum = sum - l[(row - 1) * n + k] * w[k] end
                    w[row] = sum
                end
                for row = n, 1, -1 do
                    local sum = w[row]
                    for k = row + 1, n do sum = sum - u[(row - 1) * n + k] * result[k] end
                    local diagonal = u[(row - 1) * n + row]
                    if diagonal == 0 then return false end
                    result[row] = sum / diagonal
                end
            end
            for row = 1, n do
                destination[out_base + (row - 1) * width + column] = result[row]
            end
        end
    end
    return true
end

return cpu
