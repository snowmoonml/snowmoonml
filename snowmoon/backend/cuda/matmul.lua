local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local runtime = require("snowmoon.backend.cuda.runtime")
local layout = require("snowmoon.core.layout")
local matrix_layout = require("snowmoon.backend.blas_layout")

ffi.cdef[[
int cublasCreate_v2(void **handle);
int cublasDestroy_v2(void *handle);
int cublasSetMathMode(void *handle, int mode);
int cublasSgemm_v2(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const float *alpha, const float *a, int lda, const float *b, int ldb,
    const float *beta, float *output, int ldc);
int cublasGemmEx(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const void *alpha, const void *a, int a_type, int lda, const void *b, int b_type, int ldb,
    const void *beta, void *output, int output_type, int ldc, int compute_type, int algorithm);
]]

local handle
local alpha, beta = ffi.new("float[1]", 1), ffi.new("float[1]", 0)
local limit = 2147483647
local CUDA_R_32F, CUDA_R_16BF = 0, 14
local CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT = 68, -1
local CUBLAS_STATUS_NOT_SUPPORTED = 15

local function blas_check(status, operation)
    assert(status == 0, operation .. " failed with cuBLAS status " .. status)
end

local function gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16)
    local api = runtime.load()
    local blas = api.cublas
    if not handle then
        local result = ffi.new("void *[1]")
        blas_check(blas.cublasCreate_v2(result), "cublasCreate")
        local created = ffi.gc(result[0], function(pointer) blas.cublasDestroy_v2(pointer) end)
        blas_check(blas.cublasSetMathMode(created, 2), "cublasSetMathMode") -- CUBLAS_PEDANTIC_MATH
        handle = created
    end

    local operation = bfloat16 and "cublasGemmEx" or "cublasSgemm"
    a_op, b_op = a_op and 1 or 0, b_op and 1 or 0
    for batch = 0, plan.batches - 1 do
        local a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        local result = output.buffer.data + batch * plan.rows * plan.columns
        -- C^T = B^T A^T, so the operands and the output dimensions are reversed.
        local status
        if bfloat16 then
            if a % 2 ~= 0 or b % 2 ~= 0 then
                api.check(api.cudart.cudaDeviceSynchronize(), operation)
                return false
            end
            status = blas.cublasGemmEx(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right.buffer.data + b, CUDA_R_16BF, ldb, left.buffer.data + a, CUDA_R_16BF, lda,
                beta, result, CUDA_R_32F, plan.columns, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
        else
            status = blas.cublasSgemm_v2(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right.buffer.data + b, ldb, left.buffer.data + a, lda, beta, result, plan.columns)
        end
        if status ~= 0 then
            api.check(api.cudart.cudaDeviceSynchronize(), "cuBLAS synchronization")
            if bfloat16 and status == CUBLAS_STATUS_NOT_SUPPORTED then return false end
            blas_check(status, operation)
        end
    end
    api.check(api.cudart.cudaDeviceSynchronize(), operation)
    return true
end

return function(output, plan, inputs)
    if output.count == 0 then
        return
    end
    local left, right = inputs[1], inputs[2]
    local bfloat16 = left.buffer.dtype == "bfloat16"
    local blas_supported = not bfloat16 or runtime.load().capability >= 80
    local a_op, lda = matrix_layout(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
    local b_op, ldb = matrix_layout(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
    if blas_supported and plan.inner > 0 and lda and ldb
        and math.max(plan.rows, plan.inner, plan.columns, lda, ldb) <= limit then
        if gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16) then return end
    end
    local metadata = compiler.metadata(plan.batch_shape, plan.left_batch_strides, plan.right_batch_strides)
    local args = ffi.new("sm_matmul[1]")
    local params = args[0]
    params.output, params.left, params.right, params.metadata = output.buffer.data, left.buffer.data,
        right.buffer.data, metadata
    params.count, params.rank = output.count, #plan.batch_shape
    params.rows, params.inner, params.columns = plan.rows, plan.inner, plan.columns
    params.left_offset, params.left_row_stride, params.left_inner_stride = left.offset, plan.left_row_stride,
        plan.left_inner_stride
    params.right_offset, params.right_inner_stride, params.right_column_stride = right.offset,
        plan.right_inner_stride, plan.right_column_stride
    params.bfloat16 = bfloat16 and 1 or 0
    compiler.launch("sm_matmul_kernel", output.count, args, metadata)
end
