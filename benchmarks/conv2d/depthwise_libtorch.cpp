// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int64_t side = 56, channels = 64;

torch::Tensor weights(int64_t kernel, int64_t inputs, int64_t seed) {
    auto host = torch::empty({channels, kernel, kernel, inputs}, torch::kFloat32);
    auto data = host.data_ptr<float>();
    const auto bound = std::sqrt(6.0 / (kernel * kernel * inputs));
    for (int64_t i = 0; i < host.numel(); ++i) {
        seed = (seed * 48271) % 2147483647;
        data[i] = static_cast<float>((2.0 * (seed / 2147483647.0) - 1.0) * bound);
    }
    return host.to(torch::kCUDA).permute({0, 3, 1, 2}).requires_grad_(true);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected batch 1 or 16");
        const int64_t batch = std::stoi(argv[1]);
        if (batch != 1 && batch != 16) throw std::runtime_error("expected batch 1 or 16");
        torch::set_num_threads(1);
        torch::set_num_interop_threads(1);
        at::globalContext().setAllowTF32CuBLAS(false);
        at::globalContext().setAllowTF32CuDNN(false);
        at::globalContext().setBenchmarkCuDNN(false);
        if (!at::globalContext().userEnabledCuDNN() || !torch::cuda::cudnn_is_available()) {
            throw std::runtime_error("expected LibTorch with cuDNN enabled");
        }

        auto host = torch::empty({batch, side, side, channels}, torch::kFloat32);
        for (int64_t i = 0; i < host.numel(); ++i) host.data_ptr<float>()[i] = ((i + 1) * 13 % 127 - 63) / 64.0f;
        auto input = host.to(torch::kCUDA).permute({0, 3, 1, 2}).requires_grad_(true);
        auto depthwise = weights(3, 1, 29);
        auto pointwise = weights(1, channels, 31);
        torch::optim::SGD optimizer({depthwise, pointwise}, torch::optim::SGDOptions(0.001));

        auto step = [&]() {
            input.mutable_grad() = torch::Tensor();
            optimizer.zero_grad(true);
            auto depth = torch::conv2d(input, depthwise, {}, {1, 1}, {1, 1}, {1, 1}, channels).relu();
            auto output = torch::conv2d(depth, pointwise);
            auto loss = (output * output).sum() / output.numel();
            loss.backward();
            optimizer.step();
            return loss;
        };

        const auto initial = step().item<float>();
        for (int i = 2; i <= 12; ++i) step();
        torch::cuda::synchronize();
        std::vector<double> timings;
        torch::Tensor last;
        for (int i = 0; i < 30; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            last = step();
            torch::cuda::synchronize();
            timings.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        }
        std::sort(timings.begin(), timings.end());
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
        std::cout << "libtorch batch " << batch << std::setprecision(9) << " | loss " << initial << ' ' << last.item<float>()
                  << " | p50_ms " << (timings[14] + timings[15]) / 2 << " | p95_ms " << timings[28]
                  << " | peak_allocated_bytes " << stats.allocated_bytes[0].peak
                  << " | peak_reserved_bytes " << stats.reserved_bytes[0].peak << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
