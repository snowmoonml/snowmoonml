// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/autograd/autograd.h>

#include <chrono>
#include <iostream>
#include <optional>
#include <vector>

using at::Tensor;
using Clock = std::chrono::steady_clock;

static void select_attention_backend(bool fused) {
    auto& context = at::globalContext();
    context.setSDPUseFlash(fused);
    context.setSDPUseMath(!fused);
    context.setSDPUseCuDNN(false);
    context.setSDPUseMemEfficient(false);
    context.setSDPUseOverrideable(false);
}

static std::vector<Tensor> attention_step(const std::vector<Tensor>& inputs, const Tensor& seed) {
    auto output = at::scaled_dot_product_attention(inputs[0], inputs[1], inputs[2], std::nullopt, 0.0, true);
    auto results = torch::autograd::grad({output}, inputs, {seed});
    results.insert(results.begin(), output);
    return results;
}

static void check_results(const std::vector<Tensor>& inputs, const Tensor& seed) {
    select_attention_backend(false);
    const auto reference = attention_step(inputs, seed);
    select_attention_backend(true);
    const auto candidate = attention_step(inputs, seed);
    const char* names[] = {"output", "dq", "dk", "dv"};
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const auto expected = reference[i].to(at::kFloat);
        const auto actual = candidate[i].to(at::kFloat);
        const double error = (actual - expected).norm().item<double>() / expected.norm().item<double>();
        TORCH_CHECK(error <= 0.02, "fused attention differs on ", names[i], ": ", error);
        std::cout << "Parity | " << names[i] << " | relative L2 " << error << '\n';
    }
}

static void measure(const std::vector<Tensor>& inputs, const Tensor& seed, bool fused) {
    constexpr int trials = 32;
    select_attention_backend(fused);
    c10::cuda::CUDACachingAllocator::emptyCache();
    for (int i = 0; i < 4; ++i) attention_step(inputs, seed);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    c10::cuda::CUDACachingAllocator::resetPeakStats(0);
    const auto start = Clock::now();
    for (int i = 0; i < trials; ++i) attention_step(inputs, seed);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const auto memory = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    std::cout << "Attention | " << (fused ? "Flash" : "math") << " | context " << seed.size(2)
              << " | forward and backward " << elapsed / trials << " ms"
              << " | peak allocated " << memory.allocated_bytes[0].peak
              << " | peak reserved " << memory.reserved_bytes[0].peak << '\n';
}

int main() {
    at::manual_seed(1337);
    const auto options = at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16);
    for (int context : {256, 512}) {
        const auto seed = at::randn({8, 6, context, 64}, options);
        std::vector<Tensor> inputs;
        for (int i = 0; i < 3; ++i) inputs.push_back(at::randn_like(seed).set_requires_grad(true));
        std::cout << "Context " << context << '\n';
        check_results(inputs, seed);
        for (bool fused : {false, true, true, false}) measure(inputs, seed, fused);
    }
}
