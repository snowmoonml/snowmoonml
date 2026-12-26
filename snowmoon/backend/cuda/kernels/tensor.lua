-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ void copy_element_bits(void *output, sm_index to, const void *input, sm_index from, int bytes)
{
    if (bytes == 1) ((unsigned char *)output)[to] = ((const unsigned char *)input)[from];
    else if (bytes == 2) ((unsigned short *)output)[to] = ((const unsigned short *)input)[from];
    else if (bytes == 8) ((sm_index *)output)[to] = ((const sm_index *)input)[from];
    else if (bytes == 4) ((unsigned int *)output)[to] = ((const unsigned int *)input)[from];
    else ((float *)output)[to] = ((const float *)input)[from];
}

// Dtype codes match snowmoon.core.dtype.
enum sm_dtype { sm_float32, sm_bfloat16, sm_int32, sm_int64, sm_bool, sm_float64, sm_float16 };

__device__ float read_as_float(const void *input, sm_index index, int type)
{
    if (type == sm_bool) return ((const unsigned char *)input)[index] != 0;
    if (type == sm_int32) return (float)((const int *)input)[index];
    if (type == sm_int64) return (float)((const long long *)input)[index];
    if (type == sm_float16) return decode_float16(((const unsigned short *)input)[index]);
    if (type == sm_bfloat16) return decode_bfloat16(((const unsigned short *)input)[index]);
    return ((const float *)input)[index];
}

__device__ double read_as_wide(const void *input, sm_index index, int type)
{
    if (type == sm_float64) return ((const double *)input)[index];
    return (double)read_as_float(input, index, type);
}

__device__ void copy_value(void *output, sm_index to, const void *input, sm_index from,
                           int source, int target, int *invalid)
{
    if (source == target) {
        const int bytes = source == sm_bool ? 1 : (source == sm_bfloat16 || source == sm_float16) ? 2 : (source == sm_int64 || source == sm_float64) ? 8 : 4;
        copy_element_bits(output, to, input, from, bytes);
        return;
    }

    const bool source_integer = source == sm_int32 || source == sm_int64;
    const long long integer = source_integer ? (source == sm_int64 ? ((const long long *)input)[from]
        : ((const int *)input)[from]) : 0;
    if (source_integer && target == sm_int64) {
        ((long long *)output)[to] = integer;
        return;
    }
    if (source_integer && target == sm_int32) {
        if (integer >= -2147483648LL && integer < 2147483648LL)
            ((int *)output)[to] = (int)integer;
        else if (invalid)
            atomicExch(invalid, 1);
        return;
    }

    if (target == sm_float64) {
        ((double *)output)[to] = source_integer ? (double)integer : (double)read_as_float(input, from, source);
        return;
    }

    const double value = source == sm_float64 ? ((const double *)input)[from] : read_as_float(input, from, source);
    if (target == sm_float32) ((float *)output)[to] = value;
    else if (target == sm_float16) ((unsigned short *)output)[to] = encode_float16(value);
    else if (target == sm_bfloat16) ((unsigned short *)output)[to] = encode_bfloat16(value);
    else if (target == sm_bool) ((unsigned char *)output)[to] = value != 0;
    else if (target == sm_int32 && value >= -2147483648.0 && value < 2147483648.0)
        ((int *)output)[to] = (int)value;
    else if (target == sm_int64 && value >= -9223372036854775808.0 && value < 9223372036854775808.0)
        ((long long *)output)[to] = (long long)value;
    else if (invalid) atomicExch(invalid, 1);
}

extern "C" __global__ void sm_concat_copy_kernel(const __grid_constant__ sm_concat_copy args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        const sm_index from = position(item, shape, shape + args.rank, args.rank);
        const sm_index to = position(item, shape, shape + 2 * args.rank, args.rank);
        copy_value(args.output, to, args.input, from, args.source_type, args.target_type, args.invalid);
    }
}

extern "C" __global__ void sm_fold2d_kernel(const __grid_constant__ sm_fold2d args)
{
    const sm_index *strides = args.patch_strides;
    SM_GRID_LOOP(i, args.count) {
        const sm_index sample = i / args.channels;
        const sm_index y = sample / args.width % args.height + args.pad_h;
        const sm_index x = sample % args.width + args.pad_w;
        const sm_index batch = sample / (args.height * args.width);
        const sm_index base = batch * strides[0] + i % args.channels * strides[5];
        double total = 0;
        for (sm_index ky = 0; ky < args.kernel_h; ++ky) {
            const sm_index tap_y = ky * args.dilation_h;
            if (tap_y > y) break;
            const sm_index row = (y - tap_y) / args.stride_h;
            if (row >= args.in_h || (y - tap_y) % args.stride_h != 0) continue;
            const sm_index offset = base + row * strides[1] + ky * strides[3];
            for (sm_index kx = 0; kx < args.kernel_w; ++kx) {
                const sm_index tap_x = kx * args.dilation_w;
                if (tap_x > x) break;
                const sm_index col = (x - tap_x) / args.stride_w;
                if (col >= args.in_w || (x - tap_x) % args.stride_w != 0) continue;
                const sm_index at = offset + col * strides[2] + kx * strides[4];
                total += args.float64 ? ((const double *)args.patches)[at]
                    : read_as_float(args.patches, at, args.input_type);
            }
        }
        if (args.float64) ((double *)args.output)[i] = total;
        else ((float *)args.output)[i] = (float)total;
    }
}

extern "C" __global__ void sm_predicate_kernel(const __grid_constant__ sm_predicate args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = position(i, shape, shape + args.rank, args.rank);
        const double value = read_as_wide(args.input, at, args.input_type);
        args.output[i] = args.operation == 0 ? isfinite(value) : args.operation == 1 ? isnan(value) : isinf(value);
    }
}

extern "C" __global__ void sm_boolean_reduce_kernel(const __grid_constant__ sm_boolean_reduce args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    for (sm_index i = blockIdx.x; i < args.count; i += gridDim.x) {
        const sm_index base = position(i, shape, shape + args.rank, args.rank);
        bool answer = args.all;
        for (sm_index item = threadIdx.x; item < args.reduction_count; item += blockDim.x) {
            const sm_index at = base + position(item, reduce_shape, reduce_shape + args.reduction_rank, args.reduction_rank);
            answer = read_as_wide(args.input, at, args.input_type) != 0;
            if (answer != (bool)args.all) break;
        }
        const int result = args.all ? __syncthreads_and(answer) : __syncthreads_or(answer);
        if (threadIdx.x == 0) args.output[i] = result;
    }
}

__device__ bool indexed_offset(const sm_axis_index &args, const sm_index *shape, sm_index item, sm_index &at)
{
    const sm_index index_offset = position(item, shape, shape + args.rank, args.rank);
    const long long index = read_index(args.indices, index_offset, args.index64);
    if (index < 1 || (sm_index)index > args.extent) {
        if (args.status) atomicOr((unsigned int *)args.status, 1u);
        return false;
    }
    at = position(item, shape, shape + 2 * args.rank, args.rank) + (index - 1) * args.axis_stride;
    return true;
}

extern "C" __global__ void sm_gather_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        sm_index at;
        if (indexed_offset(args, shape, item, at))
            copy_element_bits(args.output, item, args.values, at, args.value_bytes);
    }
}

extern "C" __global__ void sm_scatter_add_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        sm_index at;
        if (indexed_offset(args, shape, item, at)) {
            const sm_index from = position(item, shape, shape + 3 * args.rank, args.rank);
            if (args.value_bytes == 8)
                atomicAdd((double *)args.output + at, ((const double *)args.values)[from]);
            else
                atomicAdd((float *)args.output + at, ((const float *)args.values)[from]);
        }
    }
}

extern "C" __global__ void sm_scatter_group_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        sm_index at;
        if (indexed_offset(args, shape, item, at))
            args.links[item] = atomicExch(args.heads + at, item + 1);
    }
}

extern "C" __global__ void sm_scatter_ordered_add_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index *value_strides = shape + 3 * args.rank;
    if (args.value_bytes == 8) {
        double *output = (double *)args.output;
        const double *values = (const double *)args.values;
        SM_GRID_LOOP(at, args.output_count) {
            sm_index item = order_token_list(args.heads[at], args.links);
            if (item == 0) continue;
            double total = output[at];
            for (; item != 0; item = args.links[item - 1])
                total += values[position(item - 1, shape, value_strides, args.rank)];
            output[at] = total;
        }
        return;
    }
    float *output = (float *)args.output;
    const float *values = (const float *)args.values;
    SM_GRID_LOOP(at, args.output_count) {
        sm_index item = order_token_list(args.heads[at], args.links);
        if (item == 0) continue;
        float total = output[at];
        for (; item != 0; item = args.links[item - 1])
            total += values[position(item - 1, shape, value_strides, args.rank)];
        output[at] = total;
    }
}

]==]
