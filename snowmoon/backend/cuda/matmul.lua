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
int cublasSgemmStridedBatched(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const float *alpha, const float *a, int lda, long long stride_a, const float *b, int ldb, long long stride_b,
    const float *beta, float *output, int ldc, long long stride_out, int batches);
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

-- A batch can be submitted in groups when both inputs have regular strides
-- across the same trailing batch dimensions.
local function batch_group(plan)
    local group, left_stride, right_stride = 1, nil, nil
    for axis = #plan.batch_shape, 1, -1 do
        local extent = plan.batch_shape[axis]
        if extent > 1 then
            local left, right = plan.left_batch_strides[axis], plan.right_batch_strides[axis]
            left_stride, right_stride = left_stride or left, right_stride or right
            if left == 0 or right == 0 or left ~= left_stride * group or right ~= right_stride * group
                or group * extent > limit then
                break
            end
            group = group * extent
        end
    end
    return group, left_stride, right_stride
end

local function gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16, unbatched)
    local api = runtime.load()
    local blas = api.cublas
    if not handle then
        local result = ffi.new("void *[1]")
        blas_check(blas.cublasCreate_v2(result), "cublasCreate")
        local created = ffi.gc(result[0], function(pointer) blas.cublasDestroy_v2(pointer) end)
        blas_check(blas.cublasSetMathMode(created, 2), "cublasSetMathMode") -- CUBLAS_PEDANTIC_MATH
        handle = created
    end

    local group, left_stride, right_stride = 1
    if not bfloat16 and not unbatched then group, left_stride, right_stride = batch_group(plan) end
    local operation = bfloat16 and "cublasGemmEx" or
        (group > 1 and "cublasSgemmStridedBatched" or "cublasSgemm")
    a_op, b_op = a_op and 1 or 0, b_op and 1 or 0
    local output_stride = plan.rows * plan.columns
    local right_data, left_data = right.buffer.data, left.buffer.data
    for batch = 0, plan.batches - 1, group do
        local a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        local result = output.buffer.data + batch * output_stride
        -- C^T = B^T A^T, so the operands and the output dimensions are reversed.
        local status
        if bfloat16 then
            if a % 2 ~= 0 or b % 2 ~= 0 then
                api.check(api.cudart.cudaDeviceSynchronize(), operation)
                return false
            end
            status = blas.cublasGemmEx(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right_data + b, CUDA_R_16BF, ldb, left_data + a, CUDA_R_16BF, lda,
                beta, result, CUDA_R_32F, plan.columns, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
        elseif group > 1 then
            status = blas.cublasSgemmStridedBatched(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right_data + b, ldb, right_stride, left_data + a, lda, left_stride,
                beta, result, plan.columns, output_stride, group)
        else
            status = blas.cublasSgemm_v2(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right_data + b, ldb, left_data + a, lda, beta, result, plan.columns)
        end
        if status ~= 0 then
            api.check(api.cudart.cudaDeviceSynchronize(), "cuBLAS synchronization")
            if status == CUBLAS_STATUS_NOT_SUPPORTED then
                if group > 1 then return false, true end
                if bfloat16 then return false end
            end
            blas_check(status, operation)
        end
    end
    -- cuBLAS submits to the same default stream as Snowmoon kernels and copies.
    -- Keep the owning tensor states reachable through the final submission.
    return true, output, left, right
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
        local complete, retry = gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16)
        if complete or (retry and gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16, true)) then return end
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
