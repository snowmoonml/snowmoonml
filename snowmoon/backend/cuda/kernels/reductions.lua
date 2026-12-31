-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ double combine_reduction(double value, double next, int maximum)
{
    return maximum ? ((value != value || value >= next) ? value : next) : value + next;
}

extern "C" __global__ void sm_reduce_kernel(const __grid_constant__ sm_reduction args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    const sm_index *reduce_strides = reduce_shape + args.reduction_rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = args.offset + position(i, shape, shape + args.rank, args.rank);
        double value = args.maximum ? -1.0 / 0.0 : 0.0;
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            const sm_index at = args.reduction_rank == 1 ? item * reduce_strides[0]
                                                        : position(item, reduce_shape, reduce_strides, args.reduction_rank);
            value = combine_reduction(value, args.input[base + at], args.maximum);
        }
        args.output[i] = value;
    }
}

extern "C" __global__ void sm_reduce_contiguous_kernel(sm_contiguous_reduction args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = i * args.output_stride;
        double value = args.maximum ? -1.0 / 0.0 : 0.0;
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            const double next = args.input[base + item * args.reduction_stride];
            value = combine_reduction(value, next, args.maximum);
        }
        args.output[i] = value;
    }
}

template <typename T>
__device__ T reduction_value(T value) { return value; }

__device__ float reduction_value(unsigned short value) { return decode_bfloat16(value); }

template <typename T>
__device__ void write_extreme(const sm_typed_reduction &args, sm_index i, sm_index base,
        const sm_index *shape, const sm_index *strides)
{
    const T *input = (const T *)args.input + base;
    auto best = reduction_value(input[0]);
    sm_index winner = 1;
    sm_index winner_offset = 0;
    for (sm_index item = 1; item < args.reduction_count && best == best; ++item) {
        const sm_index offset = args.reduction_rank == 1 ? item * strides[0]
            : position(item, shape, strides, args.reduction_rank);
        const auto value = reduction_value(input[offset]);
        if (value != value || (args.minimum ? value < best : value > best)) {
            best = value;
            winner = item + 1;
            winner_offset = offset;
        }
    }
    if (!args.indices) ((T *)args.output)[i] = input[winner_offset];
    else if (args.output_type == sm_int64) ((long long *)args.output)[i] = (long long)winner;
    else ((int *)args.output)[i] = (int)winner;
}

extern "C" __global__ void sm_extreme_kernel(const __grid_constant__ sm_typed_reduction args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    const sm_index *reduce_strides = reduce_shape + args.reduction_rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = args.offset + position(i, shape, shape + args.rank, args.rank);
        switch (args.input_type) {
            case sm_float64: write_extreme<double>(args, i, base, reduce_shape, reduce_strides); break;
            case sm_bfloat16: write_extreme<unsigned short>(args, i, base, reduce_shape, reduce_strides); break;
            case sm_int32: write_extreme<int>(args, i, base, reduce_shape, reduce_strides); break;
            case sm_int64: write_extreme<long long>(args, i, base, reduce_shape, reduce_strides); break;
            default: write_extreme<float>(args, i, base, reduce_shape, reduce_strides); break;
        }
    }
}

__device__ bool prefer_argmax(float value, sm_index index, float best, sm_index winner)
{
    if (best != best) return value != value && index < winner;
    return value != value || value > best || (value == best && index < winner);
}

extern "C" __global__ void sm_argmax_contiguous(const __grid_constant__ sm_typed_reduction args)
{
    __shared__ float values[128];
    __shared__ sm_index indices[128];
    const int lane = threadIdx.x;
    for (sm_index row = blockIdx.x; row < args.count; row += gridDim.x) {
        const sm_index base = args.offset + row * args.reduction_count;
        float best = -1.0f / 0.0f;
        sm_index winner = args.reduction_count;
        for (sm_index col = lane; col < args.reduction_count; col += blockDim.x) {
            const float value = args.input_type == sm_bfloat16
                ? decode_bfloat16(((const unsigned short *)args.input)[base + col])
                : ((const float *)args.input)[base + col];
            if (prefer_argmax(value, col, best, winner)) {
                best = value;
                winner = col;
            }
        }
        values[lane] = best;
        indices[lane] = winner;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (lane < stride && prefer_argmax(values[lane + stride], indices[lane + stride],
                                               values[lane], indices[lane])) {
                values[lane] = values[lane + stride];
                indices[lane] = indices[lane + stride];
            }
            __syncthreads();
        }
        if (lane == 0) {
            if (args.output_type == sm_int64) ((long long *)args.output)[row] = indices[0] + 1;
            else ((int *)args.output)[row] = indices[0] + 1;
        }
        __syncthreads();
    }
}

template <typename T>
__device__ double mean_slice(const sm_typed_reduction &args, sm_index base,
        const sm_index *shape, const sm_index *strides)
{
    const T *input = (const T *)args.input;
    const bool round_inputs = args.output_type == sm_bfloat16 && args.input_type != sm_bfloat16;
    double total = 0.0;
    for (sm_index item = 0; item < args.reduction_count; ++item) {
        const sm_index offset = args.reduction_rank == 1 ? item * strides[0]
            : position(item, shape, strides, args.reduction_rank);
        double value = (double)reduction_value(input[base + offset]);
        if (round_inputs) value = decode_bfloat16(encode_bfloat16((float)value));
        else if (args.output_type == sm_float32) value = (float)value;
        total += value;
    }
    return args.reduction_count == 0 ? __int_as_float(0x7fc00000) : total / args.reduction_count;
}

extern "C" __global__ void sm_mean_kernel(const __grid_constant__ sm_typed_reduction args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    const sm_index *reduce_strides = reduce_shape + args.reduction_rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = args.offset + position(i, shape, shape + args.rank, args.rank);
        double value;
        switch (args.input_type) {
            case sm_float64: value = mean_slice<double>(args, base, reduce_shape, reduce_strides); break;
            case sm_bfloat16: value = mean_slice<unsigned short>(args, base, reduce_shape, reduce_strides); break;
            case sm_int32: value = mean_slice<int>(args, base, reduce_shape, reduce_strides); break;
            case sm_int64: value = mean_slice<long long>(args, base, reduce_shape, reduce_strides); break;
            default: value = mean_slice<float>(args, base, reduce_shape, reduce_strides); break;
        }
        if (args.output_type == sm_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16((float)value);
        else if (args.output_type == sm_float64) ((double *)args.output)[i] = value;
        else ((float *)args.output)[i] = (float)value;
    }
}

extern "C" __global__ void sm_double_sum_kernel(const __grid_constant__ sm_typed_reduction args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    const sm_index *reduce_strides = reduce_shape + args.reduction_rank;
    const double *input = (const double *)args.input;
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = args.offset + position(i, shape, shape + args.rank, args.rank);
        double total = 0.0;
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            total += input[base + position(item, reduce_shape, reduce_strides, args.reduction_rank)];
        }
        ((double *)args.output)[i] = total;
    }
}

template <typename T, typename Gradient>
__device__ void statistics_slice(const sm_statistical_reduction &stats, sm_index slice, sm_index base,
        const sm_index *shape, const sm_index *strides)
{
    const sm_typed_reduction &args = stats.reduction;
    const T *input = (const T *)args.input;
    const double nan = __int_as_float(0x7fc00000);
    const bool valid = args.reduction_count > 0 && stats.divisor > 0;
    double average = 0.0, squares = 0.0;
    if (valid) {
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            const sm_index offset = args.reduction_rank == 1 ? item * strides[0]
                : position(item, shape, strides, args.reduction_rank);
            const double value = reduction_value(input[base + offset]);
            const double delta = value - average;
            average += delta / (item + 1);
            squares += delta * (value - average);
        }
    }
    const double variance = valid ? squares / stats.divisor : nan;
    const double value = stats.standard_deviation ? sqrt(variance) : variance;
    if (stats.gradient) {
        const double seed = ((const Gradient *)stats.gradient)[slice];
        double scale = nan;
        if (valid) {
            if (stats.standard_deviation) scale = value == 0.0 ? 0.0 : seed / (stats.divisor * value);
            else scale = 2.0 * seed / stats.divisor;
        }
        const sm_index start = (slice / stats.inner) * args.reduction_count * stats.inner + slice % stats.inner;
        Gradient *output = (Gradient *)args.output;
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            const sm_index offset = args.reduction_rank == 1 ? item * strides[0]
                : position(item, shape, strides, args.reduction_rank);
            output[start + item * stats.inner] = (reduction_value(input[base + offset]) - average) * scale;
        }
    } else if (args.output_type == sm_bfloat16) {
        ((unsigned short *)args.output)[slice] = encode_bfloat16((float)value);
    } else {
        ((T *)args.output)[slice] = (T)value;
    }
}

extern "C" __global__ void sm_statistics_kernel(const __grid_constant__ sm_statistical_reduction stats)
{
    const sm_typed_reduction &args = stats.reduction;
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    const sm_index *reduce_strides = reduce_shape + args.reduction_rank;
    SM_GRID_LOOP(slice, args.count) {
        const sm_index base = args.offset + position(slice, shape, shape + args.rank, args.rank);
        if (args.input_type == sm_float64)
            statistics_slice<double, double>(stats, slice, base, reduce_shape, reduce_strides);
        else if (args.input_type == sm_bfloat16)
            statistics_slice<unsigned short, float>(stats, slice, base, reduce_shape, reduce_strides);
        else
            statistics_slice<float, float>(stats, slice, base, reduce_shape, reduce_strides);
    }
}

template <typename T, typename Accumulator>
__device__ void write_prefix(T *output, sm_index at, Accumulator value) { output[at] = (T)value; }

__device__ void write_prefix(unsigned short *output, sm_index at, double value)
{
    output[at] = encode_bfloat16((float)value);
}

template <typename T, typename Output, typename Accumulator>
__device__ void cumulative_slice(const sm_cumulative_sum &scan, sm_index slice, sm_index base, sm_index stride)
{
    const sm_typed_reduction &args = scan.reduction;
    const T *input = (const T *)args.input + base;
    const sm_index width = args.reduction_count;
    const sm_index start = (slice / scan.inner) * width * scan.inner + slice % scan.inner;
    Output *output = (Output *)args.output + start;
    Accumulator total = 0;
    for (sm_index item = 0; item < width; ++item) {
        const sm_index position = scan.reverse ? width - 1 - item : item;
        total += (Accumulator)reduction_value(input[position * stride]);
        write_prefix(output, position * scan.inner, total);
    }
}

extern "C" __global__ void sm_cumsum_kernel(const __grid_constant__ sm_cumulative_sum scan)
{
    const sm_typed_reduction &args = scan.reduction;
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index stride = shape[2 * args.rank + 1];
    SM_GRID_LOOP(slice, args.count) {
        const sm_index base = args.offset + position(slice, shape, shape + args.rank, args.rank);
        switch (args.input_type) {
            case sm_float64: cumulative_slice<double, double, double>(scan, slice, base, stride); break;
            case sm_bfloat16: cumulative_slice<unsigned short, unsigned short, double>(scan, slice, base, stride); break;
            case sm_int32:
                if (args.output_type == sm_int64) cumulative_slice<int, long long, unsigned long long>(scan, slice, base, stride);
                else cumulative_slice<int, int, unsigned long long>(scan, slice, base, stride);
                break;
            case sm_int64: cumulative_slice<long long, long long, unsigned long long>(scan, slice, base, stride); break;
            default: cumulative_slice<float, float, double>(scan, slice, base, stride); break;
        }
    }
}

__device__ double sum_block(double value)
{
    __shared__ double warp_totals[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    if (lane == 0) warp_totals[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < blockDim.x / 32 ? warp_totals[lane] : 0;
        for (int offset = 16; offset > 0; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

extern "C" __global__ void sm_sum_all_partials(sm_sum_all args)
{
    double value = 0;
    SM_GRID_LOOP(i, args.count) value += args.input[i];
    value = sum_block(value);
    if (threadIdx.x == 0) args.partials[blockIdx.x] = value;
}

extern "C" __global__ void sm_sum_all_finish(sm_sum_all args)
{
    double value = 0;
    for (sm_index i = threadIdx.x; i < args.blocks; i += blockDim.x) value += args.partials[i];
    value = sum_block(value);
    if (threadIdx.x == 0) args.output[0] = value;
}

extern "C" __global__ void sm_grad_norm_partials(const __grid_constant__ sm_grad_clip args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    double total = 0;
    SM_GRID_LOOP(i, args.count) {
        const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
        const double value = args.float64 ? ((const double *)args.input)[offset]
            : (double)((const float *)args.input)[offset];
        total += value * value;
    }
    total = sum_block(total);
    if (threadIdx.x == 0) args.partials[blockIdx.x] = total;
}

extern "C" __global__ void sm_grad_norm_finish_kernel(sm_grad_norm_finish args)
{
    double total = 0;
    for (sm_index i = threadIdx.x; i < args.count; i += blockDim.x) total += args.partials[i];
    total = sum_block(total);
    if (threadIdx.x == 0) args.result[0] = total;
}

extern "C" __global__ void sm_grad_clip_scale(const __grid_constant__ sm_grad_clip args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
        const sm_index target = args.inplace ? offset : i;
        if (args.float64) {
            ((double *)args.output)[target] = ((const double *)args.input)[offset] * args.factor;
        } else {
            ((float *)args.output)[target] = (float)((double)((const float *)args.input)[offset] * args.factor);
        }
    }
}

extern "C" __global__ void sm_grad_clip_value(const __grid_constant__ sm_grad_clip args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
        const sm_index target = args.inplace ? offset : i;
        double value = args.float64 ? ((const double *)args.input)[offset]
            : (double)((const float *)args.input)[offset];
        const double limit = args.factor;
        if (value == value) {
            if (value > limit) value = limit;
            else if (value < -limit) value = -limit;
        }
        if (args.float64) ((double *)args.output)[target] = value;
        else ((float *)args.output)[target] = (float)value;
    }
}

]==]
