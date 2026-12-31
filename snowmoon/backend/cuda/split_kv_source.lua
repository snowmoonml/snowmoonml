-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [=[
constexpr int width = 128;
constexpr int tile = 128;
constexpr int group_heads = 4;
constexpr unsigned warp = 0xffffffffu;

__device__ float sum_warp(float value) {
    for (int delta = 16; delta > 0; delta /= 2)
        value += __shfl_xor_sync(warp, value, delta);
    return value;
}

__device__ float max_warp(float value) {
    for (int delta = 16; delta > 0; delta /= 2) {
        const float other = __shfl_xor_sync(warp, value, delta);
        value = (value != value || value >= other) ? value : other;
    }
    return value;
}

extern "C" __global__ void sm_split_kv_partials(sm_split_kv args) {
    __shared__ float query[group_heads][width];
    __shared__ float weights[group_heads][tile];
    const int split = blockIdx.x % args.splits;
    const int group = blockIdx.x / args.splits;
    const int first = split * tile;
    const int size = min(tile, args.keys - first);
    const int tid = threadIdx.x, lane = tid % 32, head = tid / 32;
    const unsigned short *k = args.k + group * args.k_head_stride + (sm_index)first * width;
    const unsigned short *v = args.v + group * args.v_head_stride + (sm_index)first * width;
    // The four query heads share each key and value read.
    for (int h = 0; h < group_heads; ++h)
        query[h][tid] = decode_bfloat16(args.q[(group * group_heads + h) * width + tid]);
    __syncthreads();

    for (int position = head; position < size; position += group_heads) {
        float dots[group_heads] = {};
        #pragma unroll
        for (int feature = lane; feature < width; feature += 32) {
            const float key = decode_bfloat16(k[position * width + feature]);
            #pragma unroll
            for (int h = 0; h < group_heads; ++h)
                dots[h] = __fmaf_rn(query[h][feature], key, dots[h]);
        }
        #pragma unroll
        for (int h = 0; h < group_heads; ++h) {
            const float score = sum_warp(dots[h]) * 0.08838834764831845f;
            if (lane == 0) weights[h][position] = score;
        }
    }
    __syncthreads();

    float maximum = -1.0f / 0.0f;
    for (int position = lane; position < size; position += 32) {
        const float score = weights[head][position];
        maximum = (maximum != maximum || maximum >= score) ? maximum : score;
    }
    maximum = max_warp(maximum);
    float total = 0.0f;
    for (int position = lane; position < size; position += 32) {
        const float weight = __expf(weights[head][position] - maximum);
        weights[head][position] = weight;
        total += weight;
    }
    total = sum_warp(total);
    if (lane == 0) {
        const int slot = (group * group_heads + head) * args.splits + split;
        args.stats[2 * slot] = maximum;
        args.stats[2 * slot + 1] = total;
    }
    __syncthreads();

    float accum[group_heads] = {};
    for (int position = 0; position < size; ++position) {
        const float value = decode_bfloat16(v[position * width + tid]);
        #pragma unroll
        for (int h = 0; h < group_heads; ++h)
            accum[h] = __fmaf_rn(weights[h][position], value, accum[h]);
    }
    #pragma unroll
    for (int h = 0; h < group_heads; ++h) {
        const int slot = (group * group_heads + h) * args.splits + split;
        args.partial[slot * width + tid] = accum[h];
    }
}

extern "C" __global__ void sm_split_kv_merge(sm_split_kv args) {
    // One warp computes the split weights. Each thread combines one value feature.
    const int head = blockIdx.x, lane = threadIdx.x % 32;
    const float *stats = args.stats + head * args.splits * 2;
    const float *partial = args.partial + head * args.splits * width;
    __shared__ float denominator;
    __shared__ float weights[512];
    if (threadIdx.x < 32) {
        float maximum = -1.0f / 0.0f;
        for (int split = lane; split < args.splits; split += 32) {
            const float value = stats[2 * split];
            maximum = (maximum != maximum || maximum >= value) ? maximum : value;
        }
        maximum = max_warp(maximum);
        float sum = 0.0f;
        for (int split = lane; split < args.splits; split += 32) {
            const float weight = __expf(stats[2 * split] - maximum);
            weights[split] = weight;
            sum += weight * stats[2 * split + 1];
        }
        sum = sum_warp(sum);
        if (lane == 0) denominator = sum;
    }
    __syncthreads();
    float accum = 0.0f;
    for (int split = 0; split < args.splits; ++split)
        accum = __fmaf_rn(weights[split], partial[split * width + threadIdx.x], accum);
    args.output[head * width + threadIdx.x] = accum / denominator;
}
]=]
