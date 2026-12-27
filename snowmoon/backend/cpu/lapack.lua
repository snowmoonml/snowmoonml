-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local openblas = require("snowmoon.backend.cpu.openblas")

ffi.cdef[[
void sgesv_(const int *n, const int *nrhs, float *a, const int *lda, int *ipiv,
    float *b, const int *ldb, int *info);
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda, int *ipiv,
    double *b, const int *ldb, int *info);
void sgetrf_(const int *m, const int *n, float *a, const int *lda, int *ipiv, int *info);
void dgetrf_(const int *m, const int *n, double *a, const int *lda, int *ipiv, int *info);
void spotrf_(const char *uplo, const int *n, float *a, const int *lda, int *info);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
void spotrs_(const char *uplo, const int *n, const int *nrhs, const float *a,
    const int *lda, float *b, const int *ldb, int *info);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a,
    const int *lda, double *b, const int *ldb, int *info);
void sgeqrf_(const int *m, const int *n, float *a, const int *lda, float *tau,
    float *work, const int *lwork, int *info);
void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau,
    double *work, const int *lwork, int *info);
void sorgqr_(const int *m, const int *n, const int *k, float *a, const int *lda,
    const float *tau, float *work, const int *lwork, int *info);
void dorgqr_(const int *m, const int *n, const int *k, double *a, const int *lda,
    const double *tau, double *work, const int *lwork, int *info);
void sgesdd_(const char *jobz, const int *m, const int *n, float *a, const int *lda,
    float *s, float *u, const int *ldu, float *vt, const int *ldvt,
    float *work, const int *lwork, int *iwork, int *info);
void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda,
    double *s, double *u, const int *ldu, double *vt, const int *ldvt,
    double *work, const int *lwork, int *iwork, int *info);
void sgesvd_(const char *jobu, const char *jobvt, const int *m, const int *n, float *a,
    const int *lda, float *s, float *u, const int *ldu, float *vt, const int *ldvt,
    float *work, const int *lwork, int *info);
void dgesvd_(const char *jobu, const char *jobvt, const int *m, const int *n, double *a,
    const int *lda, double *s, double *u, const int *ldu, double *vt, const int *ldvt,
    double *work, const int *lwork, int *info);
void ssyevd_(const char *jobz, const char *uplo, const int *n, float *a, const int *lda,
    float *w, float *work, const int *lwork, int *iwork, const int *liwork, int *info);
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
    double *w, double *work, const int *lwork, int *iwork, const int *liwork, int *info);
void sgelsd_(const int *m, const int *n, const int *nrhs, float *a, const int *lda,
    float *b, const int *ldb, float *s, const float *rcond, int *rank,
    float *work, const int *lwork, int *iwork, int *info);
void dgelsd_(const int *m, const int *n, const int *nrhs, double *a, const int *lda,
    double *b, const int *ldb, double *s, const double *rcond, int *rank,
    double *work, const int *lwork, int *iwork, int *info);
void strsm_(const char *side, const char *uplo, const char *transa, const char *diag,
    const int *m, const int *n, const float *alpha, const float *a, const int *lda,
    float *b, const int *ldb);
void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
    const int *m, const int *n, const double *alpha, const double *a, const int *lda,
    double *b, const int *ldb);
void sgetri_(const int *n, float *a, const int *lda, const int *ipiv, float *work,
    const int *lwork, int *info);
void dgetri_(const int *n, double *a, const int *lda, const int *ipiv, double *work,
    const int *lwork, int *info);
void spotri_(const char *uplo, const int *n, float *a, const int *lda, int *info);
void dpotri_(const char *uplo, const int *n, double *a, const int *lda, int *info);
]]

local function symbols(prefix)
    if openblas == false then return nil end
    local lib = openblas.library
    local names = { "gesv_", "getrf_", "potrf_", "potrs_", "geqrf_", "orgqr_", "gesdd_", "gesvd_", "syevd_", "gelsd_", "trsm_", "getri_", "potri_" }
    local result = {}
    for _, name in ipairs(names) do
        local ok, fn = pcall(function() return lib[prefix .. name] end)
        if not ok or fn == nil then return nil end
        result[string.gsub(name, "_$", "")] = fn
    end
    return result
end

local double, single = symbols("d"), symbols("s")
local ascent = "L"
local limit = 2147483647

local function float_layout(format)
    if format == "float64" then
        return double or error("LAPACK double symbols unavailable"), "double"
    end
    return single or error("LAPACK single symbols unavailable"), "float"
end

local function available(format)
    if format == "float64" then return double ~= nil end
    return single ~= nil
end

local function finite(data, offset, count)
    for index = 0, count - 1 do
        local value = data[offset + index]
        if value ~= value or value == math.huge or value == -math.huge then return false end
    end
    return true
end

local function allocation(format, count)
    return format == "float64" and ffi.new("double[?]", count) or ffi.new("float[?]", count)
end

local function load_matrix(source, offset, n, destination)
    for row = 0, n - 1 do
        for column = 0, n - 1 do destination[row + column * n] = source[offset + row * n + column] end
    end
end

local function load_rect(source, offset, rows, columns, destination)
    for row = 0, rows - 1 do
        for column = 0, columns - 1 do
            destination[row + column * rows] = source[offset + row * columns + column]
        end
    end
end

local function load_rhs(source, offset, n, width, destination)
    for row = 0, n - 1 do
        for column = 0, width - 1 do
            destination[row + column * n] = source[offset + row * width + column]
        end
    end
end

local function store_rhs(source, destination, offset, n, width)
    for row = 0, n - 1 do
        for column = 0, width - 1 do
            destination[offset + row * width + column] = source[row + column * n]
        end
    end
end

local function solve_batch(format, source, source_base, rhs, rhs_base, destination, destination_base,
    n, width, inverse)
    local ops = format == "float64" and double or single
    local a, b = allocation(format, n * n), allocation(format, n * width)
    load_matrix(source, source_base, n, a)
    if inverse then
        for row = 0, n - 1 do
            for column = 0, width - 1 do b[row + column * n] = row == column and 1 or 0 end
        end
    else
        load_rhs(rhs, rhs_base, n, width, b)
    end
    local nn, nrhs = ffi.new("int[1]", n), ffi.new("int[1]", width)
    local ipiv, info = ffi.new("int[?]", n), ffi.new("int[1]")
    ops.gesv(nn, nrhs, a, nn, ipiv, b, nn, info)
    if info[0] ~= 0 then return 0 end
    store_rhs(b, destination, destination_base, n, width)
    return 1
end

local lapack = {}

function lapack.available(format) return available(format) end


local function scale_ok(data, offset, count)
    local maximum, minimum = 0, math.huge
    for index = 0, count - 1 do
        local value = data[offset + index]
        if value ~= value or value == math.huge or value == -math.huge then return false end
        local magnitude = math.abs(value)
        if magnitude > maximum then maximum = magnitude end
        if magnitude > 0 and magnitude < minimum then minimum = magnitude end
    end
    return maximum <= 1e100 and (maximum == 0 or minimum >= 1e-100)
end

local function triangular_batch(format, source, matrix_base, rhs, rhs_base, destination,
    destination_base, n, width, side, upper, unit)
    local ops = format == "float64" and double or single
    local a = allocation(format, n * n)
    load_matrix(source, matrix_base, n, a)
    if not unit then
        for index = 0, n - 1 do
            if a[index + index * n] == 0 then return 0 end
        end
    end
    local rows, columns = side == "L" and n or width, side == "L" and width or n
    if side == "R" then rows, columns = width, n end
    local b = allocation(format, rows * columns)
    load_rhs(rhs, rhs_base, rows, columns, b)
    local m, nn = ffi.new("int[1]", rows), ffi.new("int[1]", columns)
    local lda = ffi.new("int[1]", n)
    local ldb = ffi.new("int[1]", math.max(1, rows))
    local uplo, diag = upper and "U" or "L", unit and "U" or "N"
    local one = format == "float64" and ffi.new("double[1]", 1) or ffi.new("float[1]", 1)
    ops.trsm(side, uplo, "N", diag, m, nn, one, a, lda, b, ldb)
    store_rhs(b, destination, destination_base, rows, columns)
    return 1
end

function lapack.triangular(matrix, rhs, output, batches, n, width, name, upper, unit, batch_map)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit or width > limit then return nil end
    local source, rhs_data, destination = matrix.buffer.data, rhs.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not scale_ok(source, matrix.offset + batch * n * n, n * n) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not scale_ok(rhs_data, rhs.offset + rhs_batch * n * width, n * width) then return nil end
    end
    for batch = 0, batches - 1 do
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local status = triangular_batch(format, source, matrix.offset + batch * n * n,
            rhs_data, rhs.offset + rhs_batch * n * width,
            destination, output.offset + batch * n * width, n, width, "L", upper, unit)
        if status == 0 then error(name .. " matrix is singular", 0) end
    end
    return true
end

function lapack.triangular_right(matrix, rhs, output, batches, n, rows, name, upper, unit, batch_map)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit or rows > limit then return nil end
    local source, rhs_data, destination = matrix.buffer.data, rhs.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not scale_ok(source, matrix.offset + batch * n * n, n * n) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not scale_ok(rhs_data, rhs.offset + rhs_batch * rows * n, rows * n) then return nil end
    end
    for batch = 0, batches - 1 do
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local status = triangular_batch(format, source, matrix.offset + batch * n * n,
            rhs_data, rhs.offset + rhs_batch * rows * n,
            destination, output.offset + batch * rows * n, n, rows, "R", upper, unit)
        if status == 0 then error(name .. " matrix is singular", 0) end
    end
    return true
end

function lapack.solve(matrix, rhs, output, batches, n, width, batch_map, name)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit or width > limit then return nil end
    local source, rhs_data, destination = matrix.buffer.data, rhs.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, matrix.offset + batch * n * n, n * n) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not finite(rhs_data, rhs.offset + rhs_batch * n * width, n * width) then return nil end
    end
    for batch = 0, batches - 1 do
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local status = solve_batch(format, source, matrix.offset + batch * n * n,
            rhs_data, rhs.offset + rhs_batch * n * width,
            destination, output.offset + batch * n * width, n, width, false)
        if status == 0 then error(name .. " matrix is singular", 0) end
    end
    return true
end

function lapack.inverse(matrix, output, batches, n, name)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit or n == 0 then return nil end
    local ops = format == "float64" and double or single
    local source, destination = matrix.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, matrix.offset + batch * n * n, n * n) then return nil end
    end
    local nn = ffi.new("int[1]", n)
    for batch = 0, batches - 1 do
        local a = allocation(format, n * n)
        load_matrix(source, matrix.offset + batch * n * n, n, a)
        local ipiv, info = ffi.new("int[?]", n), ffi.new("int[1]")
        ops.getrf(nn, nn, a, nn, ipiv, info)
        if info[0] < 0 then return nil end
        if info[0] > 0 then error(name .. " matrix is singular", 0) end
        local query, query_length = allocation(format, 1), ffi.new("int[1]", -1)
        ops.getri(nn, a, nn, ipiv, query, query_length, info)
        if info[0] ~= 0 then return nil end
        local words = math.floor(query[0])
        assert(words >= 1 and words <= limit, "invalid OpenBLAS LAPACK workspace size")
        local work, length = allocation(format, words), ffi.new("int[1]", words)
        ops.getri(nn, a, nn, ipiv, work, length, info)
        if info[0] ~= 0 then return nil end
        store_rhs(a, destination, output.offset + batch * n * n, n, n)
    end
    return true
end

local function factor_batch(format, source, source_base, n, factor_dest)
    local ops = format == "float64" and double or single
    local a = allocation(format, n * n)
    load_matrix(source, source_base, n, a)
    local nn = ffi.new("int[1]", n)
    local ipiv, info = ffi.new("int[?]", n), ffi.new("int[1]")
    ops.getrf(nn, nn, a, nn, ipiv, info)
    return a, ipiv, info[0]
end

function lapack.det(matrix, output, batches, n)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit then return nil end
    local source, destination = matrix.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, matrix.offset + batch * n * n, n * n) then return nil end
    end
    for batch = 0, batches - 1 do
        local a, ipiv, info = factor_batch(format, source, matrix.offset + batch * n * n, n)
        local value = 0
        if info == 0 then
            local determinant, sign = 1, 1
            for index = 0, n - 1 do
                if ipiv[index] ~= index + 1 then sign = -sign end
                determinant = determinant * a[index + index * n]
            end
            value = determinant * sign
        end
        destination[output.offset + batch] = value
    end
    return true
end

function lapack.slogdet(matrix, sign_output, log_output, batches, n)
    local format = matrix.buffer.dtype
    if not available(format) or n > limit then return nil end
    local source = matrix.buffer.data
    local sign_data, log_data = sign_output.buffer.data, log_output.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, matrix.offset + batch * n * n, n * n) then return nil end
    end
    for batch = 0, batches - 1 do
        local a, ipiv, info = factor_batch(format, source, matrix.offset + batch * n * n, n)
        if info ~= 0 then
            sign_data[sign_output.offset + batch] = 0
            log_data[log_output.offset + batch] = -math.huge
        else
            local sign, logabs, singular = 1, 0, false
            for index = 0, n - 1 do
                if ipiv[index] ~= index + 1 then sign = -sign end
                local diagonal = a[index + index * n]
                if diagonal == 0 then singular = true break end
                if diagonal < 0 then sign = -sign end
                logabs = logabs + math.log(math.abs(diagonal))
            end
            sign_data[sign_output.offset + batch] = singular and 0 or sign
            log_data[log_output.offset + batch] = singular and -math.huge or logabs
        end
    end
    return true
end

function lapack.cholesky(input, output, batches, n, name)
    local format = input.buffer.dtype
    if not available(format) or n > limit then return nil end
    local ops = format == "float64" and double or single
    local source, destination = input.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, input.offset + batch * n * n, n * n) then return nil end
    end
    for batch = 0, batches - 1 do
        local a = allocation(format, n * n)
        load_matrix(source, input.offset + batch * n * n, n, a)
        local nn, info = ffi.new("int[1]", n), ffi.new("int[1]")
        ops.potrf(ascent, nn, a, nn, info)
        if info[0] > 0 then error(name .. " requires a positive-definite matrix", 0) end
        if info[0] < 0 then return nil end
        local base = output.offset + batch * n * n
        for row = 0, n - 1 do
            for column = 0, n - 1 do
                destination[base + row * n + column] = row >= column and a[row + column * n] or 0
            end
        end
    end
    return true
end

function lapack.cholesky_inverse(factor, output, batches, n, upper)
    local format = factor.buffer.dtype
    if not available(format) or n > limit or n == 0 then return nil end
    local ops = format == "float64" and double or single
    local source, destination = factor.buffer.data, output.buffer.data
    for batch = 0, batches - 1 do
        local base = factor.offset + batch * n * n
        if not scale_ok(source, base, n * n) then return nil end
        for row = 0, n - 1 do
            if source[base + row * n + row] == 0 then return nil end
        end
    end
    local nn = ffi.new("int[1]", n)
    local uplo = upper and "U" or "L"
    for batch = 0, batches - 1 do
        local a = allocation(format, n * n)
        load_matrix(source, factor.offset + batch * n * n, n, a)
        local info = ffi.new("int[1]")
        ops.potri(uplo, nn, a, nn, info)
        if info[0] ~= 0 then return nil end
        local out_base = output.offset + batch * n * n
        for row = 0, n - 1 do
            for column = 0, n - 1 do
                local value
                if upper then
                    value = row <= column and a[row + column * n] or a[column + row * n]
                else
                    value = row >= column and a[row + column * n] or a[column + row * n]
                end
                destination[out_base + row * n + column] = value
            end
        end
    end
    return true
end

function lapack.cholesky_solve(matrix, rhs, solution, batches, n, width, batch_map, refine)
    if refine ~= nil and refine > 0 then return nil end
    local format = matrix.buffer.dtype
    if not available(format) or n > limit or width > limit then return nil end
    local ops = format == "float64" and double or single
    local source, rhs_data, destination = matrix.buffer.data, rhs.buffer.data, solution.buffer.data
    for batch = 0, batches - 1 do
        if not finite(source, matrix.offset + batch * n * n, n * n) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not finite(rhs_data, rhs.offset + rhs_batch * n * width, n * width) then return nil end
    end
    for batch = 0, batches - 1 do
        local a, b = allocation(format, n * n), allocation(format, n * width)
        load_matrix(source, matrix.offset + batch * n * n, n, a)
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        load_rhs(rhs_data, rhs.offset + rhs_batch * n * width, n, width, b)
        local nn, nrhs, info = ffi.new("int[1]", n), ffi.new("int[1]", width), ffi.new("int[1]")
        ops.potrf(ascent, nn, a, nn, info)
        if info[0] > 0 then return false end
        if info[0] < 0 then return nil end
        ops.potrs(ascent, nn, nrhs, a, nn, b, nn, info)
        if info[0] ~= 0 then return false end
        store_rhs(b, destination, solution.offset + batch * n * width, n, width)
    end
    return true
end

local function workspace(format, query)
    local words = format == "float64" and query[0] or query[0]
    assert(words >= 1 and words <= limit and words % 1 == 0, "invalid OpenBLAS LAPACK workspace size")
    return words
end

function lapack.qr(input, orthogonal, upper, batches, rows, columns, complete)
    local format = input.buffer.dtype
    if not available(format) or rows > limit or columns > limit then return nil end
    local ops = format == "float64" and double or single
    local source, q_data, r_data = input.buffer.data, orthogonal.buffer.data, upper.buffer.data
    local width = rows * columns
    for batch = 0, batches - 1 do
        if not finite(source, input.offset + batch * width, width) then return nil end
    end
    local steps = math.min(rows, columns)
    local q_columns = complete and rows or steps
    local r_rows = complete and rows or steps
    local mm, nn, kk = ffi.new("int[1]", rows), ffi.new("int[1]", columns), ffi.new("int[1]", steps)
    local qn = ffi.new("int[1]", q_columns)
    local query_length = ffi.new("int[1]", -1)
    local query, info = allocation(format, 1), ffi.new("int[1]")
    local allocation_columns = math.max(columns, q_columns)
    for batch = 0, batches - 1 do
        local a = allocation(format, rows * allocation_columns)
        load_rect(source, input.offset + batch * width, rows, columns, a)
        local tau = allocation(format, steps)
        ops.geqrf(mm, nn, a, mm, tau, query, query_length, info)
        if info[0] ~= 0 then return nil end
        local qr_words = workspace(format, query)
        local work = allocation(format, qr_words)
        local length = ffi.new("int[1]", qr_words)
        ops.geqrf(mm, nn, a, mm, tau, work, length, info)
        if info[0] ~= 0 then return nil end
        local r_base = batch * r_rows * columns
        for row = 0, r_rows - 1 do
            for column = 0, columns - 1 do
                r_data[r_base + row * columns + column] = row <= column and a[row + column * rows] or 0
            end
        end
        local q_words = qr_words
        if q_columns > 0 then
            ops.orgqr(mm, qn, kk, a, mm, tau, query, query_length, info)
            if info[0] ~= 0 then return nil end
            local org_words = workspace(format, query)
            if org_words > q_words then
                work = allocation(format, org_words)
                q_words = org_words
            end
            local length_q = ffi.new("int[1]", q_words)
            ops.orgqr(mm, qn, kk, a, mm, tau, work, length_q, info)
            if info[0] ~= 0 then return nil end
        end
        local q_base = batch * rows * q_columns
        for row = 0, rows - 1 do
            for column = 0, q_columns - 1 do
                q_data[q_base + row * q_columns + column] = a[row + column * rows]
            end
        end
        if steps == rows then
            for row = 0, rows - 1 do
                local index = q_base + row * q_columns + steps - 1
                q_data[index] = -q_data[index]
            end
            for column = 0, columns - 1 do
                local index = r_base + (steps - 1) * columns + column
                r_data[index] = -r_data[index]
            end
        end
    end
    return true
end

function lapack.svd(input, left, singular, right_transposed, batches, input_rows, input_columns,
    sweeps, tolerance)
    local format = input.buffer.dtype
    if not available(format) or input_rows > limit or input_columns > limit then return nil end
    local ops = format == "float64" and double or single
    local source = input.buffer.data
    local width = input_rows * input_columns
    for batch = 0, batches - 1 do
        if not scale_ok(source, input.offset + batch * width, width) then return nil end
    end
    local k = math.min(input_rows, input_columns)
    if k == 0 then return nil end
    local m, n, kk = ffi.new("int[1]", input_rows), ffi.new("int[1]", input_columns), ffi.new("int[1]", k)
    local lda, ldu, ldvt = ffi.new("int[1]", input_rows), ffi.new("int[1]", input_rows), ffi.new("int[1]", k)
    local iwork = ffi.new("int[?]", 8 * k)
    local query, info = allocation(format, 1), ffi.new("int[1]")
    local query_length = ffi.new("int[1]", -1)
    for batch = 0, batches - 1 do
        local a = allocation(format, input_rows * input_columns)
        load_rect(source, input.offset + batch * width, input_rows, input_columns, a)
        local u = allocation(format, input_rows * k)
        local vt = allocation(format, k * input_columns)
        local s = allocation(format, k)
        ops.gesdd("S", m, n, a, lda, s, u, ldu, vt, ldvt, query, query_length, iwork, info)
        if info[0] ~= 0 then return nil end
        local words = (format == "float64" and query[0] or query[0])
        assert(words >= 1 and words <= limit and words % 1 == 0, "invalid OpenBLAS LAPACK workspace size")
        local work = allocation(format, math.floor(words))
        local length = ffi.new("int[1]", math.floor(words))
        ops.gesdd("S", m, n, a, lda, s, u, ldu, vt, ldvt, work, length, iwork, info)
        if info[0] ~= 0 then return nil end
        local s_base = singular.offset + batch * k
        for index = 0, k - 1 do singular.buffer.data[s_base + index] = s[index] end
        local left_base = batch * input_rows * k
        local left_data = left.buffer.data
        for row = 0, input_rows - 1 do
            for column = 0, k - 1 do left_data[left_base + row * k + column] = u[row + column * input_rows] end
        end
        local right_base = batch * k * input_columns
        local right_data = right_transposed.buffer.data
        for row = 0, k - 1 do
            for column = 0, input_columns - 1 do
                right_data[right_base + row * input_columns + column] = vt[row + column * k]
            end
        end
    end
    return true
end

function lapack.svd_values(input, singular, batches, input_rows, input_columns, sweeps, tolerance)
    local format = input.buffer.dtype
    if not available(format) or input_rows > limit or input_columns > limit then return nil end
    local ops = format == "float64" and double or single
    local source = input.buffer.data
    local width = input_rows * input_columns
    for batch = 0, batches - 1 do
        if not scale_ok(source, input.offset + batch * width, width) then return nil end
    end
    local k = math.min(input_rows, input_columns)
    if k == 0 then return nil end
    local m, n = ffi.new("int[1]", input_rows), ffi.new("int[1]", input_columns)
    local lda, ld = ffi.new("int[1]", input_rows), ffi.new("int[1]", 1)
    local query, info = allocation(format, 1), ffi.new("int[1]")
    local query_length = ffi.new("int[1]", -1)
    local dummy = allocation(format, 1)
    for batch = 0, batches - 1 do
        local a = allocation(format, input_rows * input_columns)
        load_rect(source, input.offset + batch * width, input_rows, input_columns, a)
        local s = allocation(format, k)
        ops.gesvd("N", "N", m, n, a, lda, s, dummy, ld, dummy, ld, query, query_length, info)
        if info[0] ~= 0 then return nil end
        local words = (format == "float64" and query[0] or query[0])
        assert(words >= 1 and words <= limit and words % 1 == 0, "invalid OpenBLAS LAPACK workspace size")
        local work = allocation(format, math.floor(words))
        local length = ffi.new("int[1]", math.floor(words))
        ops.gesvd("N", "N", m, n, a, lda, s, dummy, ld, dummy, ld, work, length, info)
        if info[0] ~= 0 then return nil end
        local base = singular.offset + batch * k
        for index = 0, k - 1 do singular.buffer.data[base + index] = s[index] end
    end
    return true
end

local function eigh(vectors_flag, input, values, vectors, batches, n)
    local format = input.buffer.dtype
    if not available(format) or n > limit then return nil end
    local ops = format == "float64" and double or single
    local source = input.buffer.data
    for batch = 0, batches - 1 do
        local base = input.offset + batch * n * n
        if not scale_ok(source, base, n * n) then return nil end
        local symmetry_tolerance = format == "float32" and 1e-5 or 1e-11
        for row = 0, n - 1 do
            for column = row + 1, n - 1 do
                local left_value, right_value = source[base + row * n + column], source[base + column * n + row]
                local scale = math.max(1, math.abs(left_value), math.abs(right_value))
                if math.abs(left_value - right_value) > symmetry_tolerance * scale then return nil end
            end
        end
    end
    local nn = ffi.new("int[1]", n)
    local jobz = vectors_flag and "V" or "N"
    local info = ffi.new("int[1]")
    local query, iquery = allocation(format, 1), ffi.new("int[1]")
    local qlength, iq_length = ffi.new("int[1]", -1), ffi.new("int[1]", -1)
    for batch = 0, batches - 1 do
        local base = input.offset + batch * n * n
        local a = allocation(format, n * n)
        for row = 0, n - 1 do
            for column = 0, n - 1 do
                local first, second = source[base + row * n + column], source[base + column * n + row]
                a[row + column * n] = (first + second) * 0.5
            end
        end
        local w = allocation(format, n)
        ops.syevd(jobz, ascent, nn, a, nn, w, query, qlength, iquery, iq_length, info)
        if info[0] ~= 0 then return nil end
        local words = math.floor(format == "float64" and query[0] or query[0])
        local iwords = iquery[0]
        assert(words >= 1 and words <= limit and iwords >= 1 and iwords <= limit,
            "invalid OpenBLAS LAPACK workspace size")
        local work, iwork = allocation(format, words), ffi.new("int[?]", iwords)
        local length, ilength = ffi.new("int[1]", words), ffi.new("int[1]", iwords)
        ops.syevd(jobz, ascent, nn, a, nn, w, work, length, iwork, ilength, info)
        if info[0] ~= 0 then return nil end
        local values_base = values.offset + batch * n
        for index = 0, n - 1 do values.buffer.data[values_base + index] = w[index] end
        if vectors_flag then
            local vector_base = vectors.offset + batch * n * n
            for column = 0, n - 1 do
                local orientation, total = 0, n * (n + 1) / 2
                for row = 0, n - 1 do orientation = orientation + (row + 1) * a[row + column * n] end
                local sign = orientation < 0 and -1 or 1
                for row = 0, n - 1 do
                    vectors.buffer.data[vector_base + row * n + column] = sign * a[row + column * n]
                end
            end
        end
    end
    return true
end

function lapack.eigh(input, values, vectors, batches, n, sweeps, tolerance)
    return eigh(true, input, values, vectors, batches, n)
end

function lapack.eigvalsh(input, values, batches, n, sweeps, tolerance)
    return eigh(false, input, values, nil, batches, n)
end

function lapack.lstsq(input, rhs, solution, batches, rows, columns, width, refine, batch_map)
    if refine ~= nil and refine > 0 then return nil end
    local format = input.buffer.dtype
    if not available(format) or rows < columns or rows > limit or columns > limit or width > limit then
        return nil
    end
    local ops = format == "float64" and double or single
    local source, rhs_data, output = input.buffer.data, rhs.buffer.data, solution.buffer.data
    for batch = 0, batches - 1 do
        if not scale_ok(source, input.offset + batch * rows * columns, rows * columns) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not scale_ok(rhs_data, rhs.offset + rhs_batch * rows * width, rows * width) then return nil end
    end
    local m, n, nrhs = ffi.new("int[1]", rows), ffi.new("int[1]", columns), ffi.new("int[1]", width)
    local lda, ldb = ffi.new("int[1]", rows), ffi.new("int[1]", rows)
    local query, info = allocation(format, 1), ffi.new("int[1]")
    local query_length = ffi.new("int[1]", -1)
    local rcond = format == "float64" and ffi.new("double[1]", -1) or ffi.new("float[1]", -1)
    local iwork = ffi.new("int[?]", math.max(1, 7 * math.min(rows, columns)))
    local rank = ffi.new("int[1]")
    for batch = 0, batches - 1 do
        local a = allocation(format, rows * columns)
        load_rect(source, input.offset + batch * rows * columns, rows, columns, a)
        local b = allocation(format, rows * width)
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        load_rhs(rhs_data, rhs.offset + rhs_batch * rows * width, rows, width, b)
        local s = allocation(format, math.min(rows, columns))
        ops.gelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, query, query_length, iwork, info)
        if info[0] ~= 0 then return nil end
        local words = math.floor(format == "float64" and query[0] or query[0])
        assert(words >= 1 and words <= limit, "invalid OpenBLAS LAPACK workspace size")
        local work = allocation(format, words)
        local length = ffi.new("int[1]", words)
        ops.gelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work, length, iwork, info)
        if info[0] ~= 0 or rank[0] < columns then return nil end
        local out_base = solution.offset + batch * columns * width
        for row = 0, columns - 1 do
            for column = 0, width - 1 do
                output[out_base + row * width + column] = b[row + column * rows]
            end
        end
    end
    return true
end

function lapack.lu_solve(permutation, lower, upper, rhs, solution, batches, n, width, transpose, batch_map)
    local format = permutation.buffer.dtype
    if not available(format) or n > limit or width > limit then return nil end
    local ops = format == "float64" and double or single
    local p_data, l_data, u_data = permutation.buffer.data, lower.buffer.data, upper.buffer.data
    local rhs_data, destination = rhs.buffer.data, solution.buffer.data
    for batch = 0, batches - 1 do
        if not scale_ok(p_data, permutation.offset + batch * n * n, n * n)
            or not scale_ok(l_data, lower.offset + batch * n * n, n * n)
            or not scale_ok(u_data, upper.offset + batch * n * n, n * n) then return nil end
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        if not scale_ok(rhs_data, rhs.offset + rhs_batch * n * width, n * width) then return nil end
    end
    local nn, nrhs = ffi.new("int[1]", n), ffi.new("int[1]", width)
    local lda, ldb = ffi.new("int[1]", n), ffi.new("int[1]", n)
    local one = format == "float64" and ffi.new("double[1]", 1) or ffi.new("float[1]", 1)
    for batch = 0, batches - 1 do
        local p_base = permutation.offset + batch * n * n
        local l_base = lower.offset + batch * n * n
        local u_base = upper.offset + batch * n * n
        local rhs_batch = batch_map and batch_map[batch + 1] or batch
        local b = allocation(format, n * width)
        load_rhs(rhs_data, rhs.offset + rhs_batch * n * width, n, width, b)
        for row = 0, n - 1 do
            if u_data[u_base + row * n + row] == 0 then return false end
        end
        local work = b
        if not transpose then
            local transformed = allocation(format, n * width)
            for column = 0, width - 1 do
                for row = 0, n - 1 do
                    local sum = 0
                    for k = 0, n - 1 do
                        sum = sum + p_data[p_base + k * n + row] * b[k + column * n]
                    end
                    transformed[row + column * n] = sum
                end
            end
            work = transformed
            local a = allocation(format, n * n)
            load_matrix(l_data, l_base, n, a)
            ops.trsm("L", "L", "N", "U", nn, nrhs, one, a, lda, work, ldb)
            load_matrix(u_data, u_base, n, a)
            ops.trsm("L", "U", "N", "N", nn, nrhs, one, a, lda, work, ldb)
        else
            local a = allocation(format, n * n)
            load_matrix(u_data, u_base, n, a)
            ops.trsm("L", "U", "T", "N", nn, nrhs, one, a, lda, work, ldb)
            load_matrix(l_data, l_base, n, a)
            ops.trsm("L", "L", "T", "U", nn, nrhs, one, a, lda, work, ldb)
            local permuted = allocation(format, n * width)
            for column = 0, width - 1 do
                for row = 0, n - 1 do
                    local sum = 0
                    for k = 0, n - 1 do
                        sum = sum + p_data[p_base + row * n + k] * work[k + column * n]
                    end
                    permuted[row + column * n] = sum
                end
            end
            work = permuted
        end
        store_rhs(work, destination, solution.offset + batch * n * width, n, width)
    end
    return true
end

function lapack.lu(input, permutation, lower, upper, batches, rows, columns)
    local format = input.buffer.dtype
    if not available(format) or rows > limit or columns > limit then return nil end
    local ops = format == "float64" and double or single
    local source = input.buffer.data
    local width = rows * columns
    for batch = 0, batches - 1 do
        if not scale_ok(source, input.offset + batch * width, width) then return nil end
    end
    local k = math.min(rows, columns)
    if k == 0 then return nil end
    local m, n = ffi.new("int[1]", rows), ffi.new("int[1]", columns)
    local lda = ffi.new("int[1]", rows)
    for batch = 0, batches - 1 do
        local a = allocation(format, width)
        load_rect(source, input.offset + batch * width, rows, columns, a)
        local ipiv, info = ffi.new("int[?]", k), ffi.new("int[1]")
        ops.getrf(m, n, a, lda, ipiv, info)
        if info[0] < 0 then return nil end
        if info[0] > 0 then return false end
        local perm = {}
        for row = 1, rows do perm[row] = row end
        for step = 1, k do
            local pivot = ipiv[step - 1]
            if pivot ~= step then perm[step], perm[pivot] = perm[pivot], perm[step] end
        end
        local permutation_data, lower_data, upper_data = permutation.buffer.data, lower.buffer.data, upper.buffer.data
        local p_base = permutation.offset + batch * rows * rows
        for row = 1, rows do
            for column = 1, rows do permutation_data[p_base + (row - 1) * rows + column - 1] = 0 end
        end
        for row = 1, rows do
            permutation_data[p_base + (perm[row] - 1) * rows + row - 1] = 1
        end
        local l_base = lower.offset + batch * rows * k
        for row = 1, rows do
            for column = 1, k do
                local value
                if row == column then value = 1
                elseif row > column then value = a[(row - 1) + (column - 1) * rows]
                else value = 0 end
                lower_data[l_base + (row - 1) * k + column - 1] = value
            end
        end
        local u_base = upper.offset + batch * k * columns
        for row = 1, k do
            for column = 1, columns do
                local value = (row <= column) and a[(row - 1) + (column - 1) * rows] or 0
                upper_data[u_base + (row - 1) * columns + column - 1] = value
            end
        end
    end
    return true
end

return lapack
