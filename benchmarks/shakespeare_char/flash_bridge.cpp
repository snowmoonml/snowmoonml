// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <ATen/ops/_scaled_dot_product_flash_attention_backward.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <exception>
#include <string>

using at::Tensor;

struct FlashInput {
    float* data;
    std::int64_t strides[4];
};

struct FlashState {
    Tensor query, key, value, output, logsumexp, seq_q, seq_k, rng, unused;
    c10::SymInt max_q, max_k;
    double scale;
};

static thread_local std::string last_error;

static at::TensorOptions float_cuda() {
    return at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
}

static Tensor bf16_input(const FlashInput& input, at::IntArrayRef shape) {
    return at::from_blob(input.data, shape, at::IntArrayRef(input.strides, 4), float_cuda())
        .to(at::kBFloat16, false, false, at::MemoryFormat::Contiguous);
}

extern "C" const char* snowmoon_flash_error() {
    return last_error.c_str();
}

extern "C" int snowmoon_flash_forward(const FlashInput* inputs, const std::int64_t* sizes, double scale,
                                       float* output, int track, void** saved) {
    *saved = nullptr;
    try {
        at::NoGradGuard no_grad;
        c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream());
        const at::IntArrayRef shape(sizes, 4);
        auto query = bf16_input(inputs[0], shape);
        auto key = bf16_input(inputs[1], shape);
        auto value = bf16_input(inputs[2], shape);
        auto [result, lse, seq_q, seq_k, max_q, max_k, rng, unused, mask] =
            at::_scaled_dot_product_flash_attention(query, key, value, 0.0, true, false, scale);
        at::from_blob(output, shape, float_cuda()).copy_(result);
        if (track) *saved = new FlashState{query, key, value, result, lse, seq_q, seq_k, rng, unused,
                                          max_q, max_k, scale};
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

extern "C" int snowmoon_flash_backward(void* saved, const FlashInput* gradient, float** outputs) {
    try {
        at::NoGradGuard no_grad;
        c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream());
        const auto& state = *static_cast<FlashState*>(saved);
        const auto shape = state.query.sizes();
        auto [dq, dk, dv] = at::_scaled_dot_product_flash_attention_backward(
            bf16_input(*gradient, shape), state.query, state.key, state.value, state.output, state.logsumexp,
            state.seq_q, state.seq_k, state.max_q.expect_int(), state.max_k.expect_int(),
            0.0, true, state.rng, state.unused, state.scale);
        at::from_blob(outputs[0], shape, float_cuda()).copy_(dq);
        at::from_blob(outputs[1], shape, float_cuda()).copy_(dk);
        at::from_blob(outputs[2], shape, float_cuda()).copy_(dv);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

extern "C" void snowmoon_flash_release(void* state) {
    delete static_cast<FlashState*>(state);
}

extern "C" std::int64_t snowmoon_flash_reserved() {
    return c10::cuda::CUDACachingAllocator::getDeviceStats(0).reserved_bytes[0].current;
}

extern "C" int snowmoon_flash_trim() {
    try {
        c10::cuda::CUDACachingAllocator::emptyCache();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}
