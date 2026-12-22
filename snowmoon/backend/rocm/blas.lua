-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local matrix_layout = require("snowmoon.backend.blas_layout")
local layout = require("snowmoon.core.layout")
local runtime = require("snowmoon.backend.rocm.runtime")

ffi.cdef[[
int rocblas_create_handle(void **handle);
int rocblas_destroy_handle(void *handle);
int rocblas_sgemm(void *handle, int trans_a, int trans_b, int m, int n, int k,
    const float *alpha, const float *a, int lda, const float *b, int ldb,
    const float *beta, float *c, int ldc);
]]

local handle
local one, zero = ffi.new("float[1]", 1), ffi.new("float[1]")
local function check(status, name)
    assert(status == 0, ("%s failed with rocBLAS status %d"):format(name, status))
end

local function matmul(output, plan, a, b)
    local a_op, lda = matrix_layout(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
    local b_op, ldb = matrix_layout(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
    if not lda or not ldb or math.max(plan.rows, plan.inner, plan.columns, lda, ldb) >= 2^31 then return false end
    local api = runtime.load()
    local blas = api.blas
    if not handle then
        local pointer = ffi.new("void *[1]")
        check(blas.rocblas_create_handle(pointer), "rocblas_create_handle")
        handle = ffi.gc(pointer[0], function(value)
            api.hip.hipDeviceSynchronize()
            blas.rocblas_destroy_handle(value)
        end)
    end
    local columns, rows = plan.columns, plan.rows
    for batch = 0, plan.batches - 1 do
        local lhs = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, a.offset)
        local rhs = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, b.offset)
        local destination = output.buffer.data + batch * rows * columns
        -- Interpret the row-major output as transposed column-major storage.
        check(blas.rocblas_sgemm(handle, b_op and 112 or 111, a_op and 112 or 111,
            columns, rows, plan.inner, one, b.buffer.data + rhs, ldb, a.buffer.data + lhs, lda,
            zero, destination, columns), "rocblas_sgemm")
    end
    return true
end

return matmul
