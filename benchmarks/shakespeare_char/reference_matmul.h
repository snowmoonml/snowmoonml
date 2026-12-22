// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <torch/autograd.h>
#include <torch/types.h>
#include <cstdint>

namespace shakespeare {

class CublasHandle {
    cublasHandle_t handle_;
    cudaStream_t stream_ = nullptr;

public:
    CublasHandle() {
        TORCH_CHECK(cublasCreate(&handle_) == CUBLAS_STATUS_SUCCESS, "could not create reference cuBLAS handle");
    }

    ~CublasHandle() { cublasDestroy(handle_); }

    cublasHandle_t current() {
        const auto stream = c10::cuda::getCurrentCUDAStream().stream();
        if (stream != stream_) {
            TORCH_CHECK(cublasSetStream(handle_, stream) == CUBLAS_STATUS_SUCCESS, "could not set reference cuBLAS stream");
            stream_ = stream;
        }
        return handle_;
    }
};

struct MatrixLayout {
    cublasOperation_t transpose;
    int leading;
};

inline MatrixLayout layout(const torch::Tensor& value) {
    if (value.stride(-1) == 1 && value.stride(-2) >= value.size(-1)) {
        return {CUBLAS_OP_N, static_cast<int>(value.stride(-2))};
    }
    if (value.stride(-2) == 1 && value.stride(-1) >= value.size(-2)) {
        return {CUBLAS_OP_T, static_cast<int>(value.stride(-1))};
    }
    return {CUBLAS_OP_N, 0};
}

inline torch::Tensor product(const torch::Tensor& left, const torch::Tensor& right) {
    TORCH_CHECK(left.dim() == right.dim() && (left.dim() == 2 || left.dim() == 4), "unexpected benchmark matrix rank");
    const int m = left.size(-2), k = left.size(-1), n = right.size(-1);
    const auto a_layout = layout(left), b_layout = layout(right);
    const auto* a = left.data_ptr<float>();
    const auto* b = right.data_ptr<float>();
    if (m % 8 || n % 8 || k % 8 || a_layout.leading == 0 || b_layout.leading == 0 ||
        a_layout.leading % 4 || b_layout.leading % 4 ||
        reinterpret_cast<std::uintptr_t>(a) % 16 || reinterpret_cast<std::uintptr_t>(b) % 16) {
        return torch::matmul(left, right);
    }

    auto shape = left.sizes().vec();
    shape.back() = n;
    auto output = torch::empty(shape, left.options());
    auto* c = output.data_ptr<float>();
    static thread_local CublasHandle blas;
    auto handle = blas.current();
    const float alpha = 1, beta = 0;
    constexpr auto compute = CUBLAS_COMPUTE_32F_FAST_16BF;

    if (left.dim() == 2) {
        const auto status = cublasGemmEx(handle, b_layout.transpose, a_layout.transpose, n, m, k, &alpha,
            b, CUDA_R_32F, b_layout.leading, a, CUDA_R_32F, a_layout.leading,
            &beta, c, CUDA_R_32F, n, compute, CUBLAS_GEMM_DEFAULT);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return torch::matmul(left, right);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "reference cuBLAS GEMM failed with status ", status);
    } else {
        const auto batches = left.size(0), heads = left.size(1);
        TORCH_CHECK(batches == right.size(0) && heads == right.size(1), "reference attention requires equal batch axes");
        if (left.stride(0) % 4 || right.stride(0) % 4 || left.stride(1) % 4 || right.stride(1) % 4) {
            return torch::matmul(left, right);
        }
        const bool contiguous_batch = left.stride(0) == heads * left.stride(1) && right.stride(0) == heads * right.stride(1);
        const auto groups = contiguous_batch ? 1 : batches;
        const auto group_size = contiguous_batch ? batches * heads : heads;
        for (std::int64_t group = 0; group < groups; ++group) {
            const auto status = cublasGemmStridedBatchedEx(handle, b_layout.transpose, a_layout.transpose, n, m, k,
                &alpha, b + group * right.stride(0), CUDA_R_32F, b_layout.leading, right.stride(1),
                a + group * left.stride(0), CUDA_R_32F, a_layout.leading, left.stride(1),
                &beta, c + group * heads * m * n, CUDA_R_32F, n, m * n, group_size, compute, CUBLAS_GEMM_DEFAULT);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED) return torch::matmul(left, right);
            TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "reference cuBLAS batched GEMM failed with status ", status);
        }
    }
    return output;
}

struct Bf16Product : torch::autograd::Function<Bf16Product> {
    static torch::Tensor forward(torch::autograd::AutogradContext* context, torch::Tensor left, torch::Tensor right) {
        context->save_for_backward({left, right});
        return product(left, right);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
                                                    torch::autograd::variable_list gradients) {
        const auto saved = context->get_saved_variables();
        const auto& g = gradients[0];
        return {context->needs_input_grad(0) ? product(g, saved[1].transpose(-1, -2)) : torch::Tensor{},
                context->needs_input_grad(1) ? product(saved[0].transpose(-1, -2), g) : torch::Tensor{}};
    }
};

} // namespace shakespeare
