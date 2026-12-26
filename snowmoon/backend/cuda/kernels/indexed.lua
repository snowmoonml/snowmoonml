-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ long long read_index(const void *data, sm_index offset, int index64)
{
    return index64 ? ((const long long *)data)[offset] : ((const int *)data)[offset];
}

__device__ sm_index checked_class(long long label, sm_index classes)
{
    return label >= 1 && (sm_index)label <= classes ? (sm_index)label : 0;
}

__device__ void indexed_store(void *data, sm_index index, double value, int float64)
{
    if (float64) ((double *)data)[index] = value;
    else ((float *)data)[index] = (float)value;
}

__device__ double indexed_load(const void *data, sm_index index, int float64)
{
    return float64 ? ((const double *)data)[index] : (double)((const float *)data)[index];
}

__device__ const sm_index *indexed_shape(const sm_indexed &args)
{
    return args.metadata ? args.metadata : args.inline_metadata;
}

__device__ sm_index class_index(const sm_indexed &args, const sm_index *shape, sm_index item)
{
    const sm_index offset = position(item, shape, shape + args.rank, args.rank);
    const long long index = read_index(args.indices, args.index_offset + offset, args.index64);
    // Zero marks an invalid lookup. Use a separate sentinel for observed padding.
    return index == 0 && args.zero_padding ? args.classes + 1 : checked_class(index, args.classes);
}

extern "C" __global__ void sm_indexed_read_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    SM_GRID_LOOP(i, args.count) {
        const sm_index item = i / args.width;
        const sm_index label = class_index(args, shape, item);
        if (label == args.classes + 1) {
            indexed_store(args.output, i, 0.0, args.float64);
        } else if (label == 0) {
            if (args.invalid) atomicExch(args.invalid, 1);
            else if (args.float64) indexed_store(args.output, i, __longlong_as_double(0x7ff8000000000000ULL), 1);
            else ((float *)args.output)[i] = __int_as_float(0x7fc00000);
        } else {
            const sm_index row = args.by_row ? item : label - 1;
            const sm_index column = args.by_row ? label - 1 : i % args.width;
            const sm_index index = args.value_offset + row * args.row_stride + column * args.column_stride;
            indexed_store(args.output, i, indexed_load(args.values, index, args.float64), args.float64);
        }
    }
}

extern "C" __global__ void sm_indexed_add_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    const sm_index *gradient_strides = shape + 2 * args.rank;
    SM_GRID_LOOP(item, args.count) {
        const sm_index label = class_index(args, shape, item);
        if (label == 0) continue;
        const sm_index offset = args.value_offset + position(item, shape, gradient_strides, args.rank);
        indexed_store(args.output, item * args.columns + label - 1,
            indexed_load(args.values, offset, args.float64), args.float64);
    }
}

extern "C" __global__ void sm_embedding_group_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    SM_GRID_LOOP(item, args.count / args.width) {
        const sm_index label = class_index(args, shape, item);
        if (label != 0 && label <= args.classes) args.links[item] = atomicExch(args.heads + label - 1, item + 1);
    }
}

// Buckets contain one-based input positions. Sorting each list fixes the
// accumulation order regardless of GPU scheduling.
__device__ sm_index order_token_list(sm_index head, sm_index *links)
{
    if (head == 0 || links[head - 1] == 0) return head;
    for (sm_index width = 1; ; width *= 2) {
        sm_index input = head, sorted = 0, tail = 0, merges = 0;
        while (input != 0) {
            ++merges;
            sm_index left = input, right = input, left_count = 0, right_count = width;
            while (left_count < width && right != 0) {
                ++left_count;
                right = links[right - 1];
            }
            while (left_count > 0 || (right_count > 0 && right != 0)) {
                sm_index next;
                if (left_count > 0 && (right_count == 0 || right == 0 || left < right)) {
                    next = left;
                    left = links[left - 1];
                    --left_count;
                } else {
                    next = right;
                    right = links[right - 1];
                    --right_count;
                }
                if (tail != 0) links[tail - 1] = next;
                else sorted = next;
                tail = next;
            }
            input = right;
        }
        links[tail - 1] = 0;
        head = sorted;
        if (merges == 1) break;
    }
    return head;
}

extern "C" __global__ void sm_embedding_order_kernel(sm_indexed args)
{
    SM_GRID_LOOP(row, args.classes) {
        const sm_index head = args.heads[row];
        if (head != 0 && args.links[head - 1] != 0)
            args.heads[row] = order_token_list(head, args.links);
    }
}

__device__ float embedding_gradient_value(const sm_indexed &args, sm_index item, sm_index channel)
{
    const sm_index bag = args.token_bags[item];
    const float value = ((const float *)args.values)[args.value_offset + bag * args.row_stride + channel];
    return args.token_scales ? value * args.token_scales[item] : value;
}

__device__ double embedding_gradient_value_double(const sm_indexed &args, sm_index item, sm_index channel)
{
    const sm_index bag = args.token_bags[item];
    const double value = ((const double *)args.values)[args.value_offset + bag * args.row_stride + channel];
    return args.token_scales ? value * (double)args.token_scales[item] : value;
}

extern "C" __global__ void sm_embedding_gradient_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    const sm_index *gradient_strides = shape + 2 * args.rank;
    if (args.float64) {
        SM_GRID_LOOP(i, args.classes * args.width) {
            const sm_index row = i / args.width;
            const sm_index channel = (i % args.width) * args.column_stride;
            double total = 0;
            for (sm_index item = args.heads[row]; item != 0; item = args.links[item - 1]) {
                if (args.token_bags) total += embedding_gradient_value_double(args, item - 1, channel);
                else {
                    const sm_index offset = position(item - 1, shape, gradient_strides, args.rank);
                    total += ((const double *)args.values)[args.value_offset + offset + channel];
                }
            }
            ((double *)args.output)[i] = total;
        }
        return;
    }
    SM_GRID_LOOP(i, args.classes * args.width) {
        const sm_index row = i / args.width;
        const sm_index channel = (i % args.width) * args.column_stride;
        float total = 0;
        for (sm_index item = args.heads[row]; item != 0; item = args.links[item - 1]) {
            if (args.token_bags) total += embedding_gradient_value(args, item - 1, channel);
            else {
                const sm_index offset = position(item - 1, shape, gradient_strides, args.rank);
                total += ((const float *)args.values)[args.value_offset + offset + channel];
            }
        }
        ((float *)args.output)[i] = total;
    }
}

extern "C" __global__ void sm_embedding_small_gradient_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    const sm_index *gradient_strides = shape + 2 * args.rank;
    const sm_index tokens = args.count / args.width;
    __shared__ sm_index offsets[128];
    __shared__ unsigned int matches;

    for (sm_index row = blockIdx.x; row < args.classes; row += gridDim.x) {
        for (sm_index item = threadIdx.x; item < tokens; item += blockDim.x) {
            const bool selected = class_index(args, shape, item) == row + 1;
            offsets[item] = selected ? (args.token_bags ? item : position(item, shape, gradient_strides, args.rank)) + 1 : 0;
        }
        __syncthreads();

        // All channels share the same offsets. Compact them in token order.
        if (threadIdx.x == 0) {
            unsigned int count = 0;
            for (sm_index item = 0; item < tokens; ++item) {
                const sm_index offset = offsets[item];
                if (offset != 0) offsets[count++] = offset - 1;
            }
            matches = count;
        }
        __syncthreads();

        if (args.float64) {
            for (sm_index column = threadIdx.x; column < args.width; column += blockDim.x) {
                const sm_index channel = column * args.column_stride;
                const sm_index base = args.value_offset + channel;
                double total = 0;
                for (unsigned int item = 0; item < matches; ++item) {
                    total += args.token_bags ? embedding_gradient_value_double(args, offsets[item], channel)
                                             : ((const double *)args.values)[base + offsets[item]];
                }
                ((double *)args.output)[row * args.width + column] = total;
            }
        } else {
            for (sm_index column = threadIdx.x; column < args.width; column += blockDim.x) {
                const sm_index channel = column * args.column_stride;
                const sm_index base = args.value_offset + channel;
                float total = 0;
                for (unsigned int item = 0; item < matches; ++item) {
                    total += args.token_bags ? embedding_gradient_value(args, offsets[item], channel)
                                             : ((const float *)args.values)[base + offsets[item]];
                }
                ((float *)args.output)[row * args.width + column] = total;
            }
        }
        __syncthreads();
    }
}

__device__ long long bag_offset(const sm_embedding_bag &args, sm_index bag)
{
    return read_index(args.offsets, bag * args.offset_stride, args.offset64);
}

__device__ long long bag_id(const sm_embedding_bag &args, sm_index item)
{
    return read_index(args.ids, item * args.id_stride, args.id64);
}

extern "C" __global__ void sm_embedding_bag_forward(const __grid_constant__ sm_embedding_bag args)
{
    if (args.bags == 0) {
        if (bag_offset(args, 0) != 0 || args.tokens != 0) atomicOr(args.invalid, 1);
        return;
    }
    SM_GRID_LOOP(i, args.bags * args.width) {
        const sm_index bag = i / args.width;
        const sm_index column = (i % args.width) * args.weight_column_stride;
        const long long first = bag_offset(args, bag), last = bag_offset(args, bag + 1);
        if (first < 0 || last < first || (sm_index)last > args.tokens ||
            (bag == 0 && first != 0) || (bag + 1 == args.bags && (sm_index)last != args.tokens)) {
            atomicOr(args.invalid, 1);
            continue;
        }
        double total = 0;
        sm_index count = 0;
        for (sm_index item = first; item < (sm_index)last; ++item) {
            const long long id = bag_id(args, item);
            if (id == 0 && args.zero_padding) continue;
            if (id < 1 || (sm_index)id > args.classes) {
                atomicOr(args.invalid, 2);
                continue;
            }
            const sm_index at = (id - 1) * args.weight_row_stride + column;
            const double value = indexed_load(args.weight, at, args.float64);
            const double sample = args.samples ? indexed_load(args.samples, item * args.sample_stride, args.float64) : 1.0;
            total += args.samples ? value * sample : value;
            ++count;
        }
        const double result = args.mean && count > 0 ? total / count : total;
        if (args.float64) ((double *)args.output)[i] = result;
        else ((float *)args.output)[i] = (float)result;
    }
}

extern "C" __global__ void sm_embedding_bag_backward_prepare(const __grid_constant__ sm_embedding_bag args)
{
    SM_GRID_LOOP(bag, args.bags) {
        const sm_index first = bag_offset(args, bag), last = bag_offset(args, bag + 1);
        sm_index count = last - first;
        if (args.mean && args.zero_padding) {
            for (sm_index item = first; item < last; ++item) count -= bag_id(args, item) == 0;
        }
        const float mean_scale = count > 0 ? (float)(1.0 / count) : 0;
        for (sm_index item = first; item < last; ++item) {
            const long long id = bag_id(args, item);
            if (args.token_bags) args.token_bags[item] = bag + (args.one_based ? 1 : 0);
            if (args.token_scales) {
                args.token_scales[item] = args.zero_padding && id == 0 ? 0.0f
                    : (args.samples ? (float)indexed_load(args.samples, item * args.sample_stride, args.float64)
                        : (args.mean ? mean_scale : 1.0f));
            }
            if (args.sample_gradient) {
                double total = 0;
                if (id != 0) {
                    for (sm_index column = 0; column < args.width; ++column) {
                        const sm_index w = (id - 1) * args.weight_row_stride + column * args.weight_column_stride;
                        const sm_index g = bag * args.grad_row_stride + column * args.grad_column_stride;
                        total += indexed_load(args.weight, w, args.float64)
                            * indexed_load(args.gradient, g, args.float64);
                    }
                }
                if (args.float64) ((double *)args.sample_gradient)[item] = total;
                else ((float *)args.sample_gradient)[item] = (float)total;
            }
        }
    }
}

]==]
