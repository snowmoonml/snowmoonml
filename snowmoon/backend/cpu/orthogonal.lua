-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local memory = require("snowmoon.core.memory")
local openblas = require("snowmoon.backend.cpu.openblas")

ffi.cdef[[
void dgeqrf_(const int *m, const int *n, double *a, const int *lda,
    double *tau, double *work, const int *lwork, int *info);
void dorgqr_(const int *m, const int *n, const int *k, double *a, const int *lda,
    const double *tau, double *work, const int *lwork, int *info);
]]

local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }
local lapack_qr, lapack_q
if openblas then
    local ok, qr, q = pcall(function()
        return openblas.library.dgeqrf_, openblas.library.dorgqr_
    end)
    if ok then lapack_qr, lapack_q = qr, q end
end

local function reflect(matrix, rows, columns, pivot, tau)
    if tau == 0 then return end
    local reflector = matrix + pivot * rows
    for column = pivot + 1, columns - 1 do
        local target = matrix + column * rows
        local dot = target[pivot]
        for row = pivot + 1, rows - 1 do dot = dot + reflector[row] * target[row] end
        local scale = tau * dot
        target[pivot] = target[pivot] - scale
        for row = pivot + 1, rows - 1 do target[row] = target[row] - scale * reflector[row] end
    end
end

local function factor(matrix, rows, columns, tau)
    for column = 0, columns - 1 do
        local vector = matrix + column * rows
        local diagonal, tail = vector[column], 0
        for row = column + 1, rows - 1 do tail = tail + vector[row] * vector[row] end
        if tail == 0 then
            tau[column] = 0
        else
            local beta = math.sqrt(diagonal * diagonal + tail)
            if diagonal >= 0 then beta = -beta end
            local divisor = diagonal - beta
            for row = column + 1, rows - 1 do vector[row] = vector[row] / divisor end
            tau[column] = (beta - diagonal) / beta
            vector[column] = beta
            reflect(matrix, rows, columns, column, tau[column])
        end
    end
end

local function expand_q(matrix, rows, columns, tau)
    for column = columns - 1, 0, -1 do
        reflect(matrix, rows, columns, column, tau[column])
        local vector = matrix + column * rows
        for row = 0, column - 1 do vector[row] = 0 end
        vector[column] = 1 - tau[column]
        for row = column + 1, rows - 1 do vector[row] = -tau[column] * vector[row] end
    end
end

local function work_size(query)
    local words = tonumber(query[0])
    assert(words >= 1 and words <= 2147483647 and words % 1 == 0, "invalid OpenBLAS QR workspace size")
    return words
end

local function positive_diagonal_signs(matrix, rows, columns, signs)
    for column = 0, columns - 1 do signs[column] = matrix[column * rows + column] < 0 and -1 or 1 end
end

local function openblas_q(matrix, rows, columns, tau, signs)
    local m, n = ffi.new("int[1]", rows), ffi.new("int[1]", columns)
    local info, length = ffi.new("int[1]"), ffi.new("int[1]", -1)
    local query = ffi.new("double[1]")
    lapack_qr(m, n, matrix, m, tau, query, length, info)
    assert(info[0] == 0, "OpenBLAS dgeqrf workspace query failed")
    local factor_words = work_size(query)
    lapack_q(m, n, n, matrix, m, tau, query, length, info)
    assert(info[0] == 0, "OpenBLAS dorgqr workspace query failed")
    local words = math.max(factor_words, work_size(query))
    local work = memory.allocate(words, double, "cpu")
    length[0] = words
    lapack_qr(m, n, matrix, m, tau, work, length, info)
    assert(info[0] == 0, "OpenBLAS dgeqrf failed")
    positive_diagonal_signs(matrix, rows, columns, signs)
    lapack_q(m, n, n, matrix, m, tau, work, length, info)
    assert(info[0] == 0, "OpenBLAS dorgqr failed")
end

return function(input, gain)
    local height, width = unpack(input.shape)
    local rows, columns = math.max(height, width), math.min(height, width)
    local transposed = height < width
    local values = input.buffer.data
    local matrix = memory.allocate(rows * columns, double, "cpu")
    local tau, signs = memory.allocate(columns, double, "cpu"), memory.allocate(columns, double, "cpu")
    for column = 0, columns - 1 do
        for row = 0, rows - 1 do
            local index = transposed and column * width + row or row * width + column
            matrix[column * rows + row] = values[index]
        end
    end
    if lapack_qr and rows <= 2147483647 then
        openblas_q(matrix, rows, columns, tau, signs)
    else
        factor(matrix, rows, columns, tau)
        positive_diagonal_signs(matrix, rows, columns, signs)
        expand_q(matrix, rows, columns, tau)
    end
    for column = 0, columns - 1 do
        local scale = signs[column] * gain
        for row = 0, rows - 1 do
            local index = transposed and column * width + row or row * width + column
            values[index] = matrix[column * rows + row] * scale
        end
    end
end
