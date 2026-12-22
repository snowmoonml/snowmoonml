// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void indexed_dropout(float* output, const float* input, std::int64_t count, std::uint32_t seed) {
    const auto start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (auto index = start; index < count; index += stride) {
        auto hash = static_cast<std::uint32_t>(index) + seed;
        hash = (hash ^ (hash >> 16)) * 0x9e37u;
        hash = (hash ^ (hash >> 15)) * 0x85ebu;
        hash ^= hash >> 16;
        output[index] = hash < 858993459u ? 0.0f : 1.25f * input[index];
    }
}

} // namespace

extern "C" cudaError_t shakespeare_dropout(float* output, const float* input, std::int64_t count,
                                             std::uint32_t seed, cudaStream_t stream) {
    constexpr int threads = 128;
    const auto blocks = (count + threads - 1) / threads;
    indexed_dropout<<<blocks > 65535 ? 65535 : blocks, threads, 0, stream>>>(output, input, count, seed);
    return cudaPeekAtLastError();
}
