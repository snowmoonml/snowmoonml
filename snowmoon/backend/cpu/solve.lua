-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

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

function cpu.solve(matrix, rhs, output, batches, n, width, name)
    return eliminate(matrix, rhs, output, batches, n, width, name, false, false)
end

function cpu.inverse(matrix, output, batches, n, name)
    return eliminate(matrix, nil, output, batches, n, n, name, true, false)
end

function cpu.det(matrix, output, batches, n)
    return eliminate(matrix, nil, output, batches, n, 1, nil, false, true)
end

return cpu
