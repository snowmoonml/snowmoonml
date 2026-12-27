-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local layout = require("snowmoon.core.layout")
local matrix_layout = require("snowmoon.backend.blas_layout")

ffi.cdef[[
void cblas_sgemm(int layout, int trans_a, int trans_b, int rows, int columns, int inner,
    float alpha, const float *a, int lda, const float *b, int ldb, float beta, float *output, int ldc);
void cblas_dgemm(int layout, int trans_a, int trans_b, int rows, int columns, int inner,
    double alpha, const double *a, int lda, const double *b, int ldb, double beta, double *output, int ldc);
float cblas_sdot(int n, const float *x, int incx, const float *y, int incy);
double cblas_ddot(int n, const double *x, int incx, const double *y, int incy);
float cblas_snrm2(int n, const float *x, int incx);
double cblas_dnrm2(int n, const double *x, int incx);
float cblas_sasum(int n, const float *x, int incx);
double cblas_dasum(int n, const double *x, int incx);
const char *openblas_get_config(void);
]]

local path = os.getenv("SNOWMOON_OPENBLAS")
if not path or path == "" then return false end
local blas = ffi.load(path)
local config = ffi.string(blas.openblas_get_config())
assert(not config:find("USE64BITINT", 1, true), "Snowmoon requires OpenBLAS with a 32-bit BLAS integer ABI")
local sgemm = blas.cblas_sgemm

local function matmul(output, plan, left, right)
    local a_op, lda = matrix_layout(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
    local b_op, ldb = matrix_layout(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
    if plan.inner == 0 or not lda or not ldb
        or math.max(plan.rows, plan.inner, plan.columns, lda, ldb) > 2147483647 then
        return false
    end
    local gemm = left.buffer.dtype == "float64" and blas.cblas_dgemm or sgemm
    for batch = 0, plan.batches - 1 do
        local a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        local out = output.buffer.data + batch * plan.rows * plan.columns
        gemm(101, a_op and 112 or 111, b_op and 112 or 111, plan.rows, plan.columns, plan.inner,
            1, left.buffer.data + a, lda, right.buffer.data + b, ldb, 0, out, plan.columns)
    end
    return true
end

local function finite_result(value)
    value = tonumber(value)
    if value == value and math.abs(value) < math.huge then return value end
end

local function dot(format, left, left_offset, right, right_offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_ddot(count, left + left_offset, 1, right + right_offset, 1)
    else
        value = blas.cblas_sdot(count, left + left_offset, 1, right + right_offset, 1)
    end
    return finite_result(value)
end

local function nrm2(format, data, offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_dnrm2(count, data + offset, 1)
    else
        value = blas.cblas_snrm2(count, data + offset, 1)
    end
    return finite_result(value)
end

local function asum(format, data, offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_dasum(count, data + offset, 1)
    else
        value = blas.cblas_sasum(count, data + offset, 1)
    end
    return finite_result(value)
end

-- Keep the mixed integer and float CBLAS call in the FFI interpreter on arm64.
if jit.arch == "arm64" then jit.off(matmul) end
return { matmul = matmul, dot = dot, nrm2 = nrm2, asum = asum, library = blas }
