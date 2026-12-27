-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local lapack = require("snowmoon.backend.cpu.lapack")

local cpu = {}

local function hypot(a, b)
    local aa, bb = math.abs(a), math.abs(b)
    if aa > bb then
        local ratio = b / aa
        return aa * math.sqrt(1 + ratio * ratio)
    elseif bb ~= 0 then
        local ratio = a / bb
        return bb * math.sqrt(1 + ratio * ratio)
    end
    return 0
end

-- Small matrices retain the cyclic-Jacobi path and its sweep/tolerance behavior.
local function jacobi(source, source_offset, values_data, vectors_data, values_offset, vectors_offset,
    batch, n, sweeps, tolerance)
    local base = source_offset + batch * n * n
    local matrix, basis, spectral = {}, {}, {}
    for index = 0, n * n - 1 do
        matrix[index + 1] = source[base + index]
        basis[index + 1] = 0
    end
    for index = 1, n do basis[(index - 1) * n + index] = 1 end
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
                    for row = 0, n - 1 do
                        local row_base = row * n
                        local first, second = matrix[row_base + p0 + 1], matrix[row_base + q0 + 1]
                        matrix[row_base + p0 + 1] = c * first - s * second
                        matrix[row_base + q0 + 1] = s * first + c * second
                    end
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
    for index = 1, n do spectral[index] = { matrix[(index - 1) * n + index], index } end
    table.sort(spectral, function(left, right)
        if left[1] == right[1] then return left[2] < right[2] end
        return left[1] < right[1]
    end)
    local value_base = values_offset + batch * n
    local vector_base = vectors_offset + batch * n * n
    for column = 1, n do
        local order = spectral[column][2] - 1
        values_data[value_base + column - 1] = spectral[column][1]
        local orientation = 0
        for row = 0, n - 1 do orientation = orientation + (row + 1) * basis[row * n + order + 1] end
        local sign = orientation < 0 and -1 or 1
        for row = 0, n - 1 do
            vectors_data[vector_base + row * n + column - 1] = sign * basis[row * n + order + 1]
        end
    end
end

-- Householder reduction of a symmetric matrix to tridiagonal form, with
-- accumulation of the orthogonal transformation in `matrix` (0-based).
local function tridiagonalize(matrix, diagonal, off_diagonal, n)
    for i = 0, n - 1 do diagonal[i] = matrix[(n - 1) * n + i] end
    for i = n - 1, 1, -1 do
        local scale, h = 0, 0
        for k = 0, i - 1 do scale = scale + math.abs(diagonal[k]) end
        if scale == 0 then
            off_diagonal[i] = diagonal[i - 1]
            for j = 0, i - 1 do
                diagonal[j] = matrix[(i - 1) * n + j]
                matrix[i * n + j] = 0
                matrix[j * n + i] = 0
            end
        else
            for k = 0, i - 1 do
                diagonal[k] = diagonal[k] / scale
                h = h + diagonal[k] * diagonal[k]
            end
            local f, g = diagonal[i - 1], math.sqrt(h)
            if f > 0 then g = -g end
            off_diagonal[i] = scale * g
            h = h - f * g
            diagonal[i - 1] = f - g
            for j = 0, i - 1 do off_diagonal[j] = 0 end
            for j = 0, i - 1 do
                f = diagonal[j]
                matrix[j * n + i] = f
                g = off_diagonal[j] + matrix[j * n + j] * f
                for k = j + 1, i - 1 do
                    g = g + matrix[k * n + j] * diagonal[k]
                    off_diagonal[k] = off_diagonal[k] + matrix[k * n + j] * f
                end
                off_diagonal[j] = g
            end
            f = 0
            for j = 0, i - 1 do
                off_diagonal[j] = off_diagonal[j] / h
                f = f + off_diagonal[j] * diagonal[j]
            end
            local hh = f / (h + h)
            for j = 0, i - 1 do off_diagonal[j] = off_diagonal[j] - hh * diagonal[j] end
            for j = 0, i - 1 do
                f, g = diagonal[j], off_diagonal[j]
                for k = j, i - 1 do
                    matrix[k * n + j] = matrix[k * n + j] - (f * off_diagonal[k] + g * diagonal[k])
                end
                diagonal[j] = matrix[(i - 1) * n + j]
                matrix[i * n + j] = 0
            end
        end
        diagonal[i] = h
    end
    for i = 0, n - 2 do
        matrix[(n - 1) * n + i] = matrix[i * n + i]
        matrix[i * n + i] = 1
        local h = diagonal[i + 1]
        if h ~= 0 then
            for k = 0, i do diagonal[k] = matrix[k * n + (i + 1)] / h end
            for j = 0, i do
                local g = 0
                for k = 0, i do g = g + matrix[k * n + (i + 1)] * matrix[k * n + j] end
                for k = 0, i do matrix[k * n + j] = matrix[k * n + j] - g * diagonal[k] end
            end
        end
        for k = 0, i do matrix[k * n + (i + 1)] = 0 end
    end
    for j = 0, n - 1 do
        diagonal[j] = matrix[(n - 1) * n + j]
        matrix[(n - 1) * n + j] = 0
    end
    matrix[(n - 1) * n + (n - 1)] = 1
    off_diagonal[0] = 0
end

-- Implicit QL iteration with Wilkinson shifts; rotates eigenvectors in place.
local function implicit_ql(matrix, diagonal, off_diagonal, n, tolerance, max_iterations)
    for i = 1, n - 1 do off_diagonal[i - 1] = off_diagonal[i] end
    off_diagonal[n - 1] = 0
    for l = 0, n - 1 do
        local iterations = 0
        while true do
            local m = l
            while m < n - 1 do
                local sum = math.abs(diagonal[m]) + math.abs(diagonal[m + 1])
                local edge = math.abs(off_diagonal[m])
                local threshold = tolerance and tolerance * math.max(1, sum)
                    or 1e-15 * math.max(1, sum)
                if edge <= threshold or math.abs(edge + sum) == sum then break end
                m = m + 1
            end
            if m == l then break end
            iterations = iterations + 1
            if iterations > max_iterations then return false end
            local g = (diagonal[l + 1] - diagonal[l]) / (2 * off_diagonal[l])
            local r = hypot(g, 1)
            if g >= 0 then
                g = diagonal[m] - diagonal[l] + off_diagonal[l] / (g + r)
            else
                g = diagonal[m] - diagonal[l] + off_diagonal[l] / (g - r)
            end
            local sine, cosine, shift = 1, 1, 0
            local broke = false
            for i = m - 1, l, -1 do
                local f = sine * off_diagonal[i]
                local b = cosine * off_diagonal[i]
                r = hypot(f, g)
                off_diagonal[i + 1] = r
                if r == 0 then
                    diagonal[i + 1] = diagonal[i + 1] - shift
                    off_diagonal[m] = 0
                    broke = true
                    break
                end
                sine, cosine = f / r, g / r
                g = diagonal[i + 1] - shift
                r = (diagonal[i] - g) * sine + 2 * cosine * b
                shift = sine * r
                diagonal[i + 1] = g + shift
                g = cosine * r - b
                for k = 0, n - 1 do
                    f = matrix[k * n + (i + 1)]
                    matrix[k * n + (i + 1)] = sine * matrix[k * n + i] + cosine * f
                    matrix[k * n + i] = cosine * matrix[k * n + i] - sine * f
                end
            end
            if not broke then
                diagonal[l] = diagonal[l] - shift
                off_diagonal[l] = g
                off_diagonal[m] = 0
            end
        end
    end
    return true
end

-- Symmetric eigendecomposition of a 0-based flat matrix table. Used by the
-- direct SVD Gram path to reuse the Householder/QL solver without tensor setup.
-- Returns ascending eigenvalues and corresponding 0-based eigenvector columns,
-- or nil when QL does not converge.
function cpu.symmetric(matrix, n, sweeps, tolerance)
    local diagonal, off_diagonal = {}, {}
    for index = 0, n - 1 do diagonal[index], off_diagonal[index] = 0, 0 end
    tridiagonalize(matrix, diagonal, off_diagonal, n)
    local max_iterations = math.max(60, sweeps * 30)
    if not implicit_ql(matrix, diagonal, off_diagonal, n, tolerance, max_iterations) then
        return nil
    end
    local spectral = {}
    for index = 1, n do spectral[index] = { diagonal[index - 1], index - 1 } end
    table.sort(spectral, function(left, right)
        if left[1] == right[1] then return left[2] < right[2] end
        return left[1] < right[1]
    end)
    local eigenvalues, columns = {}, {}
    for index = 1, n do
        eigenvalues[index], columns[index] = spectral[index][1], spectral[index][2]
    end
    return eigenvalues, columns
end

local function implicit_ql_values(diagonal, off_diagonal, n, tolerance, max_iterations, absolute_floor)
    tolerance = tolerance or 1e-15
    absolute_floor = absolute_floor or tolerance
    for i = 1, n - 1 do off_diagonal[i - 1] = off_diagonal[i] end
    off_diagonal[n - 1] = 0
    for l = 0, n - 1 do
        local iterations = 0
        while true do
            local m = l
            while m < n - 1 do
                local sum = math.abs(diagonal[m]) + math.abs(diagonal[m + 1])
                local edge = math.abs(off_diagonal[m])
                local threshold = math.max(absolute_floor, tolerance * sum)
                if edge <= threshold or math.abs(edge + sum) == sum then break end
                m = m + 1
            end
            if m == l then break end
            iterations = iterations + 1
            if iterations > max_iterations then return false end
            local g = (diagonal[l + 1] - diagonal[l]) / (2 * off_diagonal[l])
            local r = hypot(g, 1)
            if g >= 0 then
                g = diagonal[m] - diagonal[l] + off_diagonal[l] / (g + r)
            else
                g = diagonal[m] - diagonal[l] + off_diagonal[l] / (g - r)
            end
            local sine, cosine, shift = 1, 1, 0
            local broke = false
            for i = m - 1, l, -1 do
                local f = sine * off_diagonal[i]
                local b = cosine * off_diagonal[i]
                r = hypot(f, g)
                off_diagonal[i + 1] = r
                if r == 0 then
                    diagonal[i + 1] = diagonal[i + 1] - shift
                    off_diagonal[m] = 0
                    broke = true
                    break
                end
                sine, cosine = f / r, g / r
                g = diagonal[i + 1] - shift
                r = (diagonal[i] - g) * sine + 2 * cosine * b
                shift = sine * r
                diagonal[i + 1] = g + shift
                g = cosine * r - b
            end
            if not broke then
                diagonal[l] = diagonal[l] - shift
                off_diagonal[l] = g
                off_diagonal[m] = 0
            end
        end
    end
    return true
end

local function jacobi_values(source, source_offset, values_data, values_offset, batch, n, sweeps, tolerance, scale)
    local base = source_offset + batch * n * n
    local matrix = {}
    for index = 0, n * n - 1 do matrix[index + 1] = source[base + index] / scale end
    for _ = 1, sweeps do
        for p = 1, n - 1 do
            local p0 = p - 1
            for q = p + 1, n do
                local q0 = q - 1
                local apq = matrix[p0 * n + q0 + 1]
                if apq ~= 0 then
                    local tau = (matrix[q0 * n + q0 + 1] - matrix[p0 * n + p0 + 1]) / (2 * apq)
                    local magnitude = math.abs(tau)
                    local sign = tau >= 0 and 1 or -1
                    local t = sign / (magnitude + math.sqrt(1 + tau * tau))
                    local c = 1 / math.sqrt(1 + t * t)
                    local s = t * c
                    for row = 0, n - 1 do
                        local row_base = row * n
                        local first, second = matrix[row_base + p0 + 1], matrix[row_base + q0 + 1]
                        matrix[row_base + p0 + 1] = c * first - s * second
                        matrix[row_base + q0 + 1] = s * first + c * second
                    end
                    for column = 0, n - 1 do
                        local first, second = matrix[p0 * n + column + 1], matrix[q0 * n + column + 1]
                        matrix[p0 * n + column + 1] = c * first - s * second
                        matrix[q0 * n + column + 1] = s * first + c * second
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
            if off_max <= math.max(tolerance / scale, tolerance * diagonal_max) then break end
        end
    end
    local spectral = {}
    for index = 1, n do spectral[index] = { matrix[(index - 1) * n + index], index } end
    table.sort(spectral, function(left, right)
        if left[1] == right[1] then return left[2] < right[2] end
        return left[1] < right[1]
    end)
    local value_base = values_offset + batch * n
    for column = 1, n do values_data[value_base + column - 1] = spectral[column][1] * scale end
end

-- Values-only eigen solver used by eigvalsh and SVD singular-value paths.
function cpu.symmetric_values(matrix, n, sweeps, tolerance)
    local diagonal, off_diagonal = {}, {}
    for index = 0, n - 1 do diagonal[index], off_diagonal[index] = 0, 0 end
    tridiagonalize(matrix, diagonal, off_diagonal, n)
    local max_iterations = math.max(60, sweeps * 30)
    if not implicit_ql_values(diagonal, off_diagonal, n, tolerance, max_iterations) then return nil end
    local eigenvalues = {}
    for index = 1, n do eigenvalues[index] = diagonal[index - 1] end
    table.sort(eigenvalues)
    return eigenvalues
end

function cpu.values(input, values, batches, n, sweeps, tolerance)
    if lapack.eigvalsh(input, values, batches, n, sweeps, tolerance) then return true end
    local source = input.buffer.data
    local source_offset = input.offset
    local symmetry_tolerance = input.buffer.dtype == "float32" and 1e-5 or 1e-11
    local scales = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        local magnitude = 0
        for row = 0, n - 1 do
            for column = 0, n - 1 do
                local value = source[base + row * n + column]
                if value ~= value or value == math.huge or value == -math.huge then return false end
                magnitude = math.max(magnitude, math.abs(value))
                if n > 8 and column > row then
                    local transpose = source[base + column * n + row]
                    local scale = math.max(1, math.abs(value), math.abs(transpose))
                    if math.abs(value - transpose) > symmetry_tolerance * scale then return false end
                end
            end
        end
        scales[batch + 1] = magnitude == 0 and 1 or magnitude
    end
    if n == 0 then return true end
    local values_data, values_offset = values.buffer.data, values.offset
    if n <= 8 then
        for batch = 0, batches - 1 do
            jacobi_values(source, source_offset, values_data, values_offset, batch, n, sweeps, tolerance,
                scales[batch + 1])
        end
        return true
    end
    local max_iterations = math.max(60, sweeps * 30)
    local matrix, diagonal, off_diagonal = {}, {}, {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        local scale = scales[batch + 1]
        for index = 0, n * n - 1 do matrix[index] = source[base + index] / scale end
        for index = 0, n - 1 do diagonal[index], off_diagonal[index] = 0, 0 end
        tridiagonalize(matrix, diagonal, off_diagonal, n)
        local absolute_floor = tolerance and tolerance / scale
        if not implicit_ql_values(diagonal, off_diagonal, n, tolerance, max_iterations, absolute_floor) then
            return false
        end
        local spectral = {}
        for index = 1, n do spectral[index] = { diagonal[index - 1], index } end
        table.sort(spectral, function(left, right)
            if left[1] == right[1] then return left[2] < right[2] end
            return left[1] < right[1]
        end)
        local value_base = values_offset + batch * n
        for column = 1, n do values_data[value_base + column - 1] = spectral[column][1] * scale end
    end
    return true
end

-- Householder tridiagonalization plus implicit QL eigensolver for contiguous
-- batched CPU matrices. Returns false for non-finite inputs so the caller can
-- use the generic differentiable composition instead.
function cpu.run(input, values, vectors, batches, n, sweeps, tolerance)
    if lapack.eigh(input, values, vectors, batches, n, sweeps, tolerance) then return true end
    local source = input.buffer.data
    local source_offset = input.offset
    local symmetry_tolerance = input.buffer.dtype == "float32" and 1e-5 or 1e-11
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for row = 0, n - 1 do
            for column = 0, n - 1 do
                local value = source[base + row * n + column]
                if value ~= value or value == math.huge or value == -math.huge then
                    return false
                end
                if n > 8 and column > row then
                    local transpose = source[base + column * n + row]
                    local scale = math.max(1, math.abs(value), math.abs(transpose))
                    if math.abs(value - transpose) > symmetry_tolerance * scale then return false end
                end
            end
        end
    end
    if n == 0 then return true end
    local values_data = values.buffer.data
    local vectors_data = vectors.buffer.data
    local values_offset = values.offset
    local vectors_offset = vectors.offset
    if n <= 8 then
        for batch = 0, batches - 1 do
            jacobi(source, source_offset, values_data, vectors_data, values_offset, vectors_offset,
                batch, n, sweeps, tolerance)
        end
        return true
    end
    local max_iterations = math.max(60, sweeps * 30)
    local matrix, diagonal, off_diagonal = {}, {}, {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do matrix[index] = source[base + index] end
        for index = 0, n - 1 do diagonal[index], off_diagonal[index] = 0, 0 end
        tridiagonalize(matrix, diagonal, off_diagonal, n)
        if not implicit_ql(matrix, diagonal, off_diagonal, n, tolerance, max_iterations) then
            return false
        end
        local spectral = {}
        for index = 1, n do
            spectral[index] = { diagonal[index - 1], index }
        end
        table.sort(spectral, function(left, right)
            if left[1] == right[1] then return left[2] < right[2] end
            return left[1] < right[1]
        end)
        local value_base = values_offset + batch * n
        local vector_base = vectors_offset + batch * n * n
        for column = 1, n do
            local order = spectral[column][2] - 1
            values_data[value_base + column - 1] = spectral[column][1]
            local orientation = 0
            for row = 0, n - 1 do orientation = orientation + (row + 1) * matrix[row * n + order] end
            local sign = orientation < 0 and -1 or 1
            for row = 0, n - 1 do
                vectors_data[vector_base + row * n + column - 1] = sign * matrix[row * n + order]
            end
        end
    end
    return true
end

return cpu
