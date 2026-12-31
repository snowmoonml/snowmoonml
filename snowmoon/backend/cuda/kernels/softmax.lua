-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ T softmax_warp_sum(T value)
{
    for (int bit = 16; bit > 0; bit >>= 1) value += __shfl_xor_sync(0xffffffff, value, bit);
    return value;
}

template <bool causal>
__device__ float softmax_score(const sm_softmax_rows &args, sm_index row, int column, int query, float divisor)
{
    if (!causal) return softmax_row_input(args, row, column);
    return column <= query ? softmax_row_input(args, row, column) / divisor : -1.0f / 0.0f;
}

__device__ void cached_causal_softmax_row(sm_cached_causal_softmax args, sm_index row, int lane)
{
    float *scores = args.scores + row * args.keys;
    const sm_index visible = min(args.keys, args.offset + row % args.queries + 1);
    float maximum = -1.0f / 0.0f;
    for (sm_index col = lane; col < visible; col += 32) {
        const float value = scores[col] / args.divisor;
        maximum = (maximum != maximum || maximum >= value) ? maximum : value;
    }
    for (int bit = 16; bit > 0; bit >>= 1) {
        const float value = __shfl_xor_sync(0xffffffff, maximum, bit);
        maximum = (maximum != maximum || maximum >= value) ? maximum : value;
    }
    double sum = 0.0;
    for (sm_index col = lane; col < visible; col += 32) {
        const float weight = expf(scores[col] / args.divisor - maximum);
        scores[col] = weight;
        sum += weight;
    }
    const float denominator = softmax_warp_sum(sum);
    for (sm_index col = lane; col < args.keys; col += 32) {
        const float probability = col < visible ? scores[col] / denominator : 0.0f;
        if (args.weights) args.weights[row * args.keys + col] = encode_bfloat16(probability);
        else scores[col] = probability;
    }
}

extern "C" __global__ void sm_cached_causal_softmax_forward(sm_cached_causal_softmax args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) cached_causal_softmax_row(args, row, lane);
}

extern "C" __global__ void sm_cached_decode_softmax_forward(sm_cached_causal_softmax args)
{
    __shared__ float warp_maxima[4], maximum, denominator;
    const sm_index row = blockIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float *scores = args.scores + row * args.keys;
    unsigned short *weights = args.weights + row * args.keys;
    float local_max = -1.0f / 0.0f;
    for (sm_index col = threadIdx.x; col < args.keys; col += blockDim.x) {
        const float value = scores[col] / args.divisor;
        local_max = (local_max != local_max || local_max >= value) ? local_max : value;
    }
    for (int bit = 16; bit > 0; bit >>= 1) {
        const float value = __shfl_xor_sync(0xffffffff, local_max, bit);
        local_max = (local_max != local_max || local_max >= value) ? local_max : value;
    }
    if (lane == 0) warp_maxima[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        maximum = warp_maxima[0];
        for (int i = 1; i < 4; ++i) {
            const float value = warp_maxima[i];
            maximum = (maximum != maximum || maximum >= value) ? maximum : value;
        }
    }
    __syncthreads();
    if (!isfinite(maximum)) {
        if (warp == 0) cached_causal_softmax_row(args, row, lane);
        return;
    }
    for (sm_index col = threadIdx.x; col < args.keys; col += blockDim.x) {
        scores[col] = expf(scores[col] / args.divisor - maximum);
    }
    __syncthreads();
    if (warp == 0) {
        // Preserve the original per-lane order and FP64 warp reduction.
        double sum = 0;
        for (sm_index col = lane; col < args.keys; col += 32) sum += scores[col];
        const float total = softmax_warp_sum(sum);
        if (lane == 0) denominator = total;
    }
    __syncthreads();
    for (sm_index col = threadIdx.x; col < args.keys; col += blockDim.x) {
        weights[col] = encode_bfloat16(scores[col] / denominator);
    }
}

template <bool causal, bool dropout = false, int items = 8>
__device__ void softmax_wide_forward(const sm_softmax_rows &args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        float *weights = causal ? nullptr : args.weights + row * args.width;
        const int query = causal ? row % args.width : 0;
        float values[items];
        float maximum = -1.0f / 0.0f;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            values[item] = column < args.width
                ? softmax_score<causal>(args, row, column, query, args.divisor) : -1.0f / 0.0f;
            const float next = values[item];
            maximum = (maximum != maximum || maximum >= next) ? maximum : next;
        }
        for (int bit = 16; bit > 0; bit >>= 1) {
            const float next = __shfl_xor_sync(0xffffffff, maximum, bit);
            maximum = (maximum != maximum || maximum >= next) ? maximum : next;
        }
        double total = 0;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            values[item] = column < args.width ? expf(values[item] - maximum) : 0;
            total += values[item];
        }
        const float denominator = (float)softmax_warp_sum(total);
        if (lane == 0 && args.stats) {
            args.stats[2 * row] = maximum;
            args.stats[2 * row + 1] = 1.0f / denominator;
        }
        const float inverse = 1.0f / denominator;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            if (column < args.width) {
                if (!causal) weights[column] = values[item];
                const float probability = values[item] * inverse;
                const sm_index index = row * args.width + column;
                const float value = dropout
                    ? (dropout_keep(index, args.dropout_seed, args.dropout_threshold) ? probability * args.dropout_scale : 0.0f)
                    : probability;
                if (args.output_bfloat16) ((unsigned short *)args.output)[index] = encode_bfloat16(value);
                else ((float *)args.output)[index] = value;
            }
        }
    }
}

extern "C" __global__ void sm_log_softmax_forward(sm_softmax_rows args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = (const float *)args.input + row * args.width;
        float *output = (float *)args.output + row * args.width;
        float maximum = -1.0f / 0.0f;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = input[col];
            maximum = (maximum != maximum || maximum >= value) ? maximum : value;
        }
        for (int bit = 16; bit > 0; bit >>= 1) {
            const float value = __shfl_xor_sync(0xffffffff, maximum, bit);
            maximum = (maximum != maximum || maximum >= value) ? maximum : value;
        }
        double total = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            total += expf(input[col] - maximum);
        }
        const float denominator = softmax_warp_sum(total);
        const float log_denominator = logf(denominator);
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] = input[col] - maximum - log_denominator;
        }
    }
}

extern "C" __global__ void sm_log_softmax_backward(sm_softmax_rows args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *output_value = (const float *)args.input + row * args.width;
        const float *gradient = args.gradient + row * args.width;
        float *output = (float *)args.output + row * args.width;
        double total = 0;
        for (sm_index col = lane; col < args.width; col += 32) total += gradient[col];
        const float sum = softmax_warp_sum(total);
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] = gradient[col] - expf(output_value[col]) * sum;
        }
    }
}

extern "C" __global__ void sm_softmax_wide_forward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<false>(args);
}

extern "C" __global__ void sm_causal_softmax_forward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_forward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true, true>(args);
}

extern "C" __global__ void sm_causal_softmax_forward_512(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true, false, 16>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_forward_512(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true, true, 16>(args);
}

extern "C" __global__ void sm_causal_softmax_forward_1024(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true, false, 32>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_forward_1024(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_forward<true, true, 32>(args);
}

template <bool causal, bool dropout = false, int items = 8>
__device__ void softmax_wide_backward(const sm_softmax_rows &args)
{
    static_assert(items <= 32, "softmax max tie mask holds at most 32 items per lane");
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *weights = causal ? nullptr : args.weights + row * args.width;
        float *output = (float *)args.output + row * args.width;
        const int query = causal ? row % args.width : 0;
        const sm_index offset = position(row, args.shape, args.strides, args.rank - 1);
        const sm_index stride = args.strides[args.rank - 1];
        const float maximum = args.stats[2 * row];
        const float inverse = args.stats[2 * row + 1];
        float direct[items], weight[items];
        unsigned int max_mask = 0;
        double denominator_grad = 0;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            if (column < args.width) {
                const float score = softmax_score<causal>(args, row, column, query, args.divisor);
                float gradient = args.gradient[offset + column * stride];
                if (dropout) {
                    const sm_index index = row * args.width + column;
                    gradient = dropout_keep(index, args.dropout_seed, args.dropout_threshold)
                        ? gradient * args.dropout_scale : 0.0f;
                }
                direct[item] = gradient * inverse;
                weight[item] = causal ? expf(score - maximum) : weights[column];
                denominator_grad += -direct[item] * (weight[item] * inverse);
                max_mask |= (score == maximum ? 1u : 0u) << item;
            }
        }
        const float correction = (float)softmax_warp_sum(denominator_grad);
        double maximum_grad = 0;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            if (lane + 32 * item < args.width) {
                direct[item] = (direct[item] + correction) * weight[item];
                maximum_grad -= direct[item];
            }
        }
        const float max_grad = (float)softmax_warp_sum(maximum_grad);
        const float ties = softmax_warp_sum(__popc(max_mask));
        const float tie_grad = max_grad / ties;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            if (column < args.width) {
                const float tied = (max_mask >> item) & 1u;
                const float value = direct[item] + tied * tie_grad;
                output[column] = causal ? (column <= query ? value / args.divisor : 0.0f) : value;
            }
        }
    }
}

extern "C" __global__ void sm_softmax_wide_backward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<false>(args);
}

extern "C" __global__ void sm_causal_softmax_backward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_backward(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true, true>(args);
}

extern "C" __global__ void sm_causal_softmax_backward_512(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true, false, 16>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_backward_512(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true, true, 16>(args);
}

extern "C" __global__ void sm_causal_softmax_backward_1024(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true, false, 32>(args);
}

extern "C" __global__ void sm_causal_softmax_dropout_backward_1024(const __grid_constant__ sm_softmax_rows args)
{
    softmax_wide_backward<true, true, 32>(args);
}

extern "C" __global__ void sm_matmul_kernel(sm_matmul args)
{
    const sm_index *shape = args.metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index column = i % args.columns;
        const sm_index row = i / args.columns % args.rows;
        const sm_index batch = i / args.columns / args.rows;
        const sm_index left = args.left_offset + row * args.left_row_stride + position(batch, shape, shape + rank, rank);
        const sm_index right = args.right_offset + column * args.right_column_stride + position(batch, shape, shape + 2 * rank, rank);
        if (args.float64) {
            const double *a = (const double *)args.left;
            const double *b = (const double *)args.right;
            double value = 0;
            for (sm_index k = 0; k < args.inner; ++k) {
                value += a[left + k * args.left_inner_stride] * b[right + k * args.right_inner_stride];
            }
            ((double *)args.output)[i] = value;
        } else if (args.bfloat16 || args.float16) {
            const unsigned short *a = (const unsigned short *)args.left;
            const unsigned short *b = (const unsigned short *)args.right;
            float value = 0;
            for (sm_index k = 0; k < args.inner; ++k) {
                const unsigned short lbits = a[left + k * args.left_inner_stride];
                const unsigned short rbits = b[right + k * args.right_inner_stride];
                const float l = args.float16 ? decode_float16(lbits) : decode_bfloat16(lbits);
                const float r = args.float16 ? decode_float16(rbits) : decode_bfloat16(rbits);
                value += l * r;
            }
            ((float *)args.output)[i] = value;
        } else {
            const float *a = (const float *)args.left;
            const float *b = (const float *)args.right;
            double value = 0;
            for (sm_index k = 0; k < args.inner; ++k) {
                value += (double)a[left + k * args.left_inner_stride] * b[right + k * args.right_inner_stride];
            }
            ((float *)args.output)[i] = value;
        }
    }
}
]==]
