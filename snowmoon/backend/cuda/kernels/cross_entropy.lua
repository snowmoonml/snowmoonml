-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[extern "C" __global__ void sm_cross_entropy_targets_kernel(sm_cross_entropy_targets args)
{
    SM_GRID_LOOP(row, args.rows) {
        const long long label = read_index(args.labels, row * args.label_stride, args.index64);
        const bool active = (!args.has_ignore || label != args.ignore_index)
            && (!args.mask || read_as_float(args.mask, row * args.mask_stride, args.mask_bool ? sm_bool : sm_float32) != 0);
        if (args.flags) {
            ((float *)args.output)[row] = active ? 1.0f : 0.0f;
        } else if (args.index64) {
            ((long long *)args.output)[row] = active ? label : 1;
        } else {
            ((int *)args.output)[row] = active ? (int)label : 1;
        }
    }
}

__device__ float cross_entropy_score(const sm_cross_entropy &args, sm_index index)
{
    return args.scores_bfloat16
        ? decode_bfloat16(((const unsigned short *)args.scores)[index])
        : ((const float *)args.scores)[index];
}

__device__ void invalid_cross_entropy_row(const sm_cross_entropy &args, sm_index row)
{
    if (args.invalid) atomicExch(args.invalid, 1);
    else {
        const float nan = __int_as_float(0x7fc00000);
        args.output[row] = nan;
        args.stats[2 * row] = nan;
        args.stats[2 * row + 1] = nan;
    }
}

__device__ void finish_cross_entropy_row(const sm_cross_entropy &args, sm_index row,
    float maximum, float selected, double other_sum)
{
    // Keep the tail when the selected class has weight one.
    const float log_norm = selected == 0 ? log1p(other_sum) : log(exp((double)selected) + other_sum);
    args.stats[2 * row] = maximum;
    args.stats[2 * row + 1] = log_norm;
    args.output[row] = log_norm - selected;
}

extern "C" __global__ void sm_cross_entropy_forward(sm_cross_entropy args)
{
    SM_GRID_LOOP(row, args.rows) {
        const sm_index label = checked_class(read_index(args.labels, row, args.index64), args.classes);
        if (label == 0) {
            invalid_cross_entropy_row(args, row);
            continue;
        }
        const sm_index base = row * args.classes;
        float maximum = -1.0f / 0.0f;
        for (sm_index col = 0; col < args.classes; ++col) {
            maximum = combine_reduction(maximum, cross_entropy_score(args, base + col), 1);
        }
        double other_sum = 0;
        for (sm_index col = 0; col < args.classes; ++col) {
            if (col == label - 1) continue;
            const float shifted = cross_entropy_score(args, base + col) - maximum;
            const float weight = exp((double)shifted);
            other_sum += weight;
        }
        finish_cross_entropy_row(args, row, maximum,
            cross_entropy_score(args, base + label - 1) - maximum, other_sum);
    }
}

extern "C" __global__ void sm_cross_entropy_backward(sm_cross_entropy args)
{
    SM_GRID_LOOP(i, args.rows * args.classes) {
        const sm_index row = i / args.classes;
        const sm_index col = i - row * args.classes;
        const float shifted = cross_entropy_score(args, i) - args.stats[2 * row];
        const double log_probability = (double)shifted - args.stats[2 * row + 1];
        const bool selected = col + 1 == (sm_index)read_index(args.labels, row, args.index64);
        const float gradient = selected ? expm1(log_probability) : exp(log_probability);
        args.output[i] = args.upstream[row * args.upstream_stride] * gradient;
    }
}

extern "C" __global__ void sm_cross_entropy_rows(sm_cross_entropy args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const unsigned int label = __shfl_sync(0xffffffff,
            lane == 0 ? (unsigned int)checked_class(read_index(args.labels, row, args.index64), args.classes) : 0, 0);
        if (label == 0) {
            if (lane == 0) invalid_cross_entropy_row(args, row);
            continue;
        }

        const sm_index base = row * args.classes;
        for (sm_index col = lane; col < args.classes; col += 32) values[col] = cross_entropy_score(args, base + col);
        const float maximum = ordered_row_max(values, args.classes, lane);
        for (sm_index col = lane; col < args.classes; col += 32) {
            const float shifted = values[col] - maximum;
            values[col] = col == label - 1 ? 0 : exp((double)shifted);
        }
        const float other_sum = ordered_row_sum(values, args.classes, lane);
        if (lane == 0) {
            finish_cross_entropy_row(args, row, maximum,
                cross_entropy_score(args, base + label - 1) - maximum, other_sum);
        }
    }
}

extern "C" __global__ void sm_softmax_kernel(sm_softmax args)
{
    const sm_index *shape = args.metadata;
    const sm_index stride = args.output_stride;
    SM_GRID_LOOP(row, args.rows) {
        const sm_index source = args.offset + position(row, shape, shape + args.rank, args.rank);
        const sm_index target = row / stride * args.width * stride + row % stride;
        float maximum = -1.0f / 0.0f;
        for (sm_index column = 0; column < args.width; ++column) {
            const float value = args.input[source + column * args.input_stride];
            maximum = (maximum != maximum || maximum >= value) ? maximum : value;
        }

        double sum = 0;
        for (sm_index column = 0; column < args.width; ++column) {
            const float shift = (double)args.input[source + column * args.input_stride] - maximum;
            const float weight = exp((double)shift);
            args.output[target + column * stride] = weight;
            sum += weight;
        }
        const float denominator = sum;
        for (sm_index column = 0; column < args.width; ++column) {
            const sm_index index = target + column * stride;
            args.output[index] = (double)args.output[index] / denominator;
        }
    }
}

extern "C" __global__ void sm_softmax_rows_forward(sm_softmax_rows args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        float *weights = args.weights + row * args.width;
        void *output = (unsigned char *)args.output
            + row * args.width * (args.output_bfloat16 ? 2 : 4);
        for (sm_index col = lane; col < args.width; col += 32) {
            values[col] = softmax_row_input(args, row, (int)col);
        }
        const float maximum = ordered_row_max(values, args.width, lane);
        for (sm_index col = lane; col < args.width; col += 32) {
            const float shifted = values[col] - maximum;
            const float weight = exp((double)shifted);
            values[col] = weights[col] = weight;
        }
        const float denominator = ordered_row_sum(values, args.width, lane);
        if (lane == 0) {
            args.stats[2 * row] = maximum;
            args.stats[2 * row + 1] = denominator;
        }
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = values[col] / denominator;
            if (args.output_bfloat16) ((unsigned short *)output)[col] = encode_bfloat16(value);
            else ((float *)output)[col] = value;
        }
    }
}

extern "C" __global__ void sm_softmax_rows_backward(const __grid_constant__ sm_softmax_rows args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *weights = args.weights + row * args.width;
        float *output = (float *)args.output + row * args.width;
        const sm_index offset = position(row, args.shape, args.strides, args.rank - 1);
        const sm_index stride = args.strides[args.rank - 1];
        const float maximum = args.stats[2 * row];
        const float denominator = args.stats[2 * row + 1];

        // Differentiate division, exponentiation, and the max shift in order.
        for (sm_index col = lane; col < args.width; col += 32) {
            const float direct = args.gradient[offset + col * stride] / denominator;
            output[col] = direct;
            values[col] = -direct * (weights[col] / denominator);
        }
        const float denominator_grad = ordered_row_sum(values, args.width, lane);
        for (sm_index col = lane; col < args.width; col += 32) {
            const float shifted_grad = (output[col] + denominator_grad) * weights[col];
            output[col] = values[col] = shifted_grad;
        }
        const float maximum_grad = -ordered_row_sum(values, args.width, lane);

        for (sm_index col = lane; col < args.width; col += 32) {
            values[col] = softmax_row_input(args, row, (int)col) == maximum;
        }
        const float ties = ordered_row_sum(values, args.width, lane);
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] += (values[col] * maximum_grad) / ties;
        }
    }
}

template <typename T>
]==]
