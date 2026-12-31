-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local cast = require("snowmoon.backend.cuda.cast")
local runtime = require("snowmoon.backend.cuda.runtime")
local stream = require("snowmoon.backend.cuda.stream")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local tensor = require("snowmoon.core.tensor")
local matrix_layout = require("snowmoon.backend.blas_layout")

ffi.cdef[[
int cublasCreate_v2(void **handle);
int cublasDestroy_v2(void *handle);
int cublasSetMathMode(void *handle, int mode);
int cublasSetStream_v2(void *handle, void *stream);
int cublasSgemm_v2(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const float *alpha, const float *a, int lda, const float *b, int ldb,
    const float *beta, float *output, int ldc);
int cublasSgemmStridedBatched(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const float *alpha, const float *a, int lda, long long stride_a, const float *b, int ldb, long long stride_b,
    const float *beta, float *output, int ldc, long long stride_out, int batches);
int cublasGemmEx(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const void *alpha, const void *a, int a_type, int lda, const void *b, int b_type, int ldb,
    const void *beta, void *output, int output_type, int ldc, int compute_type, int algorithm);
int cublasGemmStridedBatchedEx(void *handle, int trans_a, int trans_b, int rows, int columns, int inner,
    const void *alpha, const void *a, int a_type, int lda, long long stride_a,
    const void *b, int b_type, int ldb, long long stride_b, const void *beta,
    void *output, int output_type, int ldc, long long stride_out, int batches, int compute_type, int algorithm);
]]

local matmul, handles = {}, {}
local alpha, beta = ffi.new("float[1]", 1), ffi.new("float[1]", 0)
local alpha_double, beta_double = ffi.new("double[1]", 1), ffi.new("double[1]", 0)
local side_blas, side_fast_blas = {}, {}
local limit = 2147483647
local CUDA_R_32F, CUDA_R_64F, CUDA_R_16F, CUDA_R_16BF = 0, 1, 2, 14
local CUBLAS_COMPUTE_32F, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT = 68, 70, -1
-- cuBLAS converts the FP32 operands internally and returns FP32 output.
local CUBLAS_COMPUTE_32F_FAST_16BF = 75
local CUBLAS_STATUS_NOT_SUPPORTED = 15

local function blas_check(status, operation)
    assert(status == 0, operation .. " failed with cuBLAS status " .. status)
end

function matmul.supports_fast_bfloat16()
    return runtime.load().capability >= 80
end

function matmul.with_precision(dtype, fn, ...)
    if dtype == "bfloat16" then
        assert(matmul.supports_fast_bfloat16(), "BF16 matmul training requires CUDA compute capability 8.0 or newer")
    end
    return precision.scope("matmul", dtype, fn, ...)
end

function matmul.with_fast_bfloat16(fn, ...)
    return matmul.with_precision("bfloat16", fn, ...)
end

local function blas_handle(blas, fast)
    local resources = stream.resources()
    local key = fast and side_fast_blas or side_blas
    if resources and resources[key] then return resources[key].handle end
    if not resources and handles[fast] then return handles[fast] end
    local result = ffi.new("void *[1]")
    blas_check(blas.cublasCreate_v2(result), "cublasCreate")
    local handle = ffi.gc(result[0], function(pointer) blas.cublasDestroy_v2(pointer) end)
    if resources then blas_check(blas.cublasSetStream_v2(handle, stream.handle()), "cublasSetStream") end
    if not fast then
        blas_check(blas.cublasSetMathMode(handle, 2), "cublasSetMathMode") -- CUBLAS_PEDANTIC_MATH
    end
    if resources then
        resources[key] = { handle = handle, close = function()
            blas_check(blas.cublasDestroy_v2(handle), "cublasDestroy")
            ffi.gc(handle, nil)
        end }
    else
        handles[fast] = handle
    end
    return handle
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

local function gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16, unbatched, fast)
    local api = runtime.load()
    local blas = api.cublas
    -- Use default math for multi-row BF16 products in an explicit BF16 scope.
    -- Keep the small products on the decode path on the existing handle.
    -- The GEMM compute type below still requests FP32 accumulation.
    local native_bf16 = bfloat16 and plan.rows >= 8 and precision.get("matmul") == "bfloat16"
        and not precision.is_deterministic()
    local handle = blas_handle(blas, fast == true or native_bf16)
    local group, left_stride, right_stride = 1
    if not unbatched then
        group, left_stride, right_stride = batch_group(plan)
        if bfloat16 and group > 1 and (left_stride % 2 ~= 0 or right_stride % 2 ~= 0) then group = 1 end
    end
    local operation = group > 1 and "cublasSgemmStridedBatched" or "cublasSgemm"
    local float64 = left.buffer.dtype == "float64"
    local float16 = left.buffer.dtype == "float16"
    local scale, bias = alpha, beta
    if float64 then scale, bias = alpha_double, beta_double end
    if bfloat16 or float16 or float64 or fast then operation = group > 1 and "cublasGemmStridedBatchedEx" or "cublasGemmEx" end
    a_op, b_op = a_op and 1 or 0, b_op and 1 or 0
    local output_stride = plan.rows * plan.columns
    local right_data, left_data = right.buffer.data, left.buffer.data
    for batch = 0, plan.batches - 1, group do
        local a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        local result = output.buffer.data + batch * output_stride
        -- C^T = B^T A^T, so the operands and the output dimensions are reversed.
        local status
        if bfloat16 or float16 or float64 or fast then
            if bfloat16 and (a % 2 ~= 0 or b % 2 ~= 0) then
                stream.synchronize()
                return false
            end
            local output_type = output.buffer.dtype == "bfloat16" and CUDA_R_16BF
                or (float64 and CUDA_R_64F or CUDA_R_32F)
            local input_type = bfloat16 and CUDA_R_16BF or (float16 and CUDA_R_16F or output_type)
            local compute_type = float64 and CUBLAS_COMPUTE_64F or (fast and CUBLAS_COMPUTE_32F_FAST_16BF or CUBLAS_COMPUTE_32F)
            if group > 1 then
                status = blas.cublasGemmStridedBatchedEx(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                    scale, right_data + b, input_type, ldb, right_stride, left_data + a, input_type, lda, left_stride,
                    bias, result, output_type, plan.columns, output_stride, group, compute_type, CUBLAS_GEMM_DEFAULT)
            else
                status = blas.cublasGemmEx(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                    scale, right_data + b, input_type, ldb, left_data + a, input_type, lda,
                    bias, result, output_type, plan.columns, compute_type, CUBLAS_GEMM_DEFAULT)
            end
        elseif group > 1 then
            status = blas.cublasSgemmStridedBatched(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right_data + b, ldb, right_stride, left_data + a, lda, left_stride,
                beta, result, plan.columns, output_stride, group)
        else
            status = blas.cublasSgemm_v2(handle, b_op, a_op, plan.columns, plan.rows, plan.inner,
                alpha, right_data + b, ldb, left_data + a, lda, beta, result, plan.columns)
        end
        if status ~= 0 then
            stream.synchronize()
            if status == CUBLAS_STATUS_NOT_SUPPORTED then
                if not fast and group > 1 then return false, true end
                if fast then return false end
                if bfloat16 or float16 or float64 then return false end
            end
            blas_check(status, operation)
        end
    end
    -- cuBLAS submits to the same stream as Snowmoon kernels and copies.
    -- Keep the owning tensor states reachable through the final submission.
    return true, output, left, right
end

local function eligible_fast_matmul(plan, left, right, lda, ldb)
    if precision.get("matmul") ~= "bfloat16" then return false end
    if plan.rows % 8 ~= 0 or plan.inner % 8 ~= 0 or plan.columns % 8 ~= 0
        or left.offset % 4 ~= 0 or right.offset % 4 ~= 0 or lda % 4 ~= 0 or ldb % 4 ~= 0 then
        return false
    end
    for axis, extent in ipairs(plan.batch_shape) do
        if extent > 1 and (plan.left_batch_strides[axis] % 4 ~= 0 or plan.right_batch_strides[axis] % 4 ~= 0) then
            return false
        end
    end
    return true
end

local function convert(input, dtype)
    local output = tensor.state(tensor.empty(input.shape, "cuda", dtype))
    cast.forward(output, nil, { input })
    return output
end

function matmul.forward(output, plan, inputs)
    if output.count == 0 then
        return
    end
    local left, right = inputs[1], inputs[2]
    if left.buffer.dtype ~= right.buffer.dtype then
        -- The temporary CUDA operands do not have to outlive this multiplication.
        if plan.round_operand == 1 then left = convert(left, "bfloat16")
        elseif plan.round_operand == 2 then right = convert(right, "bfloat16")
        elseif left.buffer.dtype == "bfloat16" then left = convert(left, "float32")
        else right = convert(right, "float32") end
        -- The packed conversion can change the operand's batch and matrix strides.
        local a_rank, b_rank = #left.shape, #right.shape
        local function batch_strides(input)
            local strides, axes = {}, #input.shape - 2
            for axis = 1, #plan.batch_shape do
                local source = axis + axes - #plan.batch_shape
                strides[axis] = source >= 1 and input.shape[source] ~= 1 and input.strides[source] or 0
            end
            return strides
        end
        plan = setmetatable({
            left_batch_strides = batch_strides(left), right_batch_strides = batch_strides(right),
            left_row_stride = left.strides[a_rank - 1] or 0, left_inner_stride = left.strides[a_rank],
            right_inner_stride = right.strides[math.max(1, b_rank - 1)],
            right_column_stride = b_rank == 1 and 0 or right.strides[b_rank],
        }, { __index = plan })
    end
    local bfloat16 = left.buffer.dtype == "bfloat16"
    local blas_supported = not bfloat16 or runtime.load().capability >= 80
    local a_op, lda = matrix_layout(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
    local b_op, ldb = matrix_layout(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
    if blas_supported and plan.inner > 0 and lda and ldb
        and math.max(plan.rows, plan.inner, plan.columns, lda, ldb) <= limit then
        if left.buffer.dtype == "float32" and eligible_fast_matmul(plan, left, right, lda, ldb)
            and gemm(output, plan, left, right, a_op, lda, b_op, ldb, false, false, true) then
            return
        end
        local complete, retry = gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16)
        if complete or (retry and gemm(output, plan, left, right, a_op, lda, b_op, ldb, bfloat16, true)) then return end
    end
    if output.buffer.dtype == "bfloat16" then
        local temporary = tensor.state(tensor.empty(output.shape, "cuda", "float32"))
        matmul.forward(temporary, plan, { left, right })
        cast.forward(output, nil, { temporary })
        return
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
    params.float64 = left.buffer.dtype == "float64" and 1 or 0
    params.float16 = left.buffer.dtype == "float16" and 1 or 0
    compiler.launch("sm_matmul_kernel", output.count, args, metadata)
end

return matmul
