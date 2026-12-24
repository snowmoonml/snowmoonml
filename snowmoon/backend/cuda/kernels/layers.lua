-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ double binary_cross_entropy_input(const sm_binary_cross_entropy &args, int slot, sm_index index)
{
    const sm_input input = args.inputs[slot];
    if (args.rank == 0) return read_flat(input, index);
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    return read(input, shape, shape + (slot + 1) * args.rank, args.rank, index);
}

extern "C" __global__ void sm_binary_cross_entropy_forward(const __grid_constant__ sm_binary_cross_entropy args)
{
    SM_GRID_LOOP(i, args.count) {
        const double x = binary_cross_entropy_input(args, 0, i);
        const double y = binary_cross_entropy_input(args, 1, i);
        const double w = binary_cross_entropy_input(args, 2, i);
        const double p = binary_cross_entropy_input(args, 3, i);
        const double negative = w * (1 - y), positive = w * p * y;
        const double dominant = x >= 0 ? negative : positive;
        const double magnitude = fabs(x);
        const double linear = dominant == 0 ? 0 : dominant * magnitude;
        args.loss[i] = linear + (negative + positive) * log1p(exp(-magnitude));
    }
}

extern "C" __global__ void sm_binary_cross_entropy_backward(const __grid_constant__ sm_binary_cross_entropy args)
{
    SM_GRID_LOOP(i, args.count) {
        const double x = binary_cross_entropy_input(args, 0, i);
        const double w = binary_cross_entropy_input(args, 2, i);
        const double p = binary_cross_entropy_input(args, 3, i);
        const double g = binary_cross_entropy_input(args, 4, i);
        const double tail = exp(-fabs(x));
        if (args.logits_gradient) {
            const double y = binary_cross_entropy_input(args, 1, i);
            const double negative = 1 - y, positive = p * y;
            const double numerator = x >= 0 ? negative - positive * tail : negative * tail - positive;
            args.logits_gradient[i] = g * w * numerator / (1 + tail);
        }
        if (args.targets_gradient) {
            const double linear = x >= 0 ? -x : (p == 0 ? 0 : -p * x);
            args.targets_gradient[i] = g * w * (linear + (p - 1) * log1p(tail));
        }
    }
}

extern "C" __global__ void sm_mul_sum_kernel(sm_mul_sum args)
{
    const sm_index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= args.count) return;
    const float *gradient = args.gradient + i * args.gradient_output_stride;
    const float *operand = args.operand + i * args.operand_output_stride;
    double total = 0.0;
    for (sm_index k = 0; k < args.extent; ++k) {
        // Match the float32 materialized product and the ordered float64 sum.
        const float product = __fmul_rn(gradient[k * args.gradient_reduce_stride],
                                       operand[k * args.operand_reduce_stride]);
        total += product;
    }
    args.output[i] = total;
}

extern "C" __global__ void sm_column_sum_partials(sm_column_sum args)
{
    __shared__ double sums[4][32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const sm_index tiles = args.row_tiles * args.column_tiles;
    for (sm_index tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const sm_index row_tile = tile / args.column_tiles;
        const sm_index column = (tile % args.column_tiles) * 32 + lane;
        const sm_index first = row_tile * args.tile_rows;
        const sm_index last = min(first + args.tile_rows, args.rows);
        double sum = 0;
        if (column < args.columns) {
            // Lanes read adjacent columns while separate warps visit different rows.
            for (sm_index row = first + warp; row < last; row += 4) {
                sum += args.input[row * args.columns + column];
            }
        }
        sums[warp][lane] = sum;
        __syncthreads();
        if (warp == 0 && column < args.columns) {
            args.partials[row_tile * args.columns + column] =
                sums[0][lane] + sums[1][lane] + sums[2][lane] + sums[3][lane];
        }
        __syncthreads();
    }
}

extern "C" __global__ void sm_column_sum_finish(sm_column_sum args)
{
    SM_GRID_LOOP(column, args.columns) {
        double sum = 0;
        for (sm_index row_tile = 0; row_tile < args.row_tiles; ++row_tile) {
            sum += args.partials[row_tile * args.columns + column];
        }
        args.output[column] = sum;
    }
}

// One warp owns each row. Sum in column order, as in the composition.
__device__ float ordered_row_sum(const float *values, sm_index width, int lane)
{
    __syncwarp();
    double sum = 0;
    if (lane == 0) {
        for (sm_index column = 0; column < width; ++column) sum += values[column];
    }
    __syncwarp();
    return __shfl_sync(0xffffffff, (float)sum, 0);
}

__device__ float ordered_row_max(const float *values, sm_index width, int lane)
{
    __syncwarp();
    float maximum = -1.0f / 0.0f;
    if (lane == 0) {
        for (sm_index col = 0; col < width; ++col) {
            maximum = combine_reduction(maximum, values[col], 1);
        }
    }
    __syncwarp();
    return __shfl_sync(0xffffffff, maximum, 0);
}

#define SM_WARP_ROWS(row, rows) \
    for (sm_index row = ((sm_index)blockIdx.x * blockDim.x + threadIdx.x) / 32; \
         row < (rows); row += (sm_index)gridDim.x * (blockDim.x / 32))

// Match the composition's double accumulation and float32 reduction result.
__device__ float warp_row_sum(double value)
{
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return __shfl_sync(0xffffffff, (float)value, 0);
}

extern "C" __global__ void sm_layer_norm_forward(sm_layer_norm args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.row_stride;
        float *centered = args.centered ? args.centered + row * args.width : nullptr;
        float *output = args.output + row * args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            values[col] = input[col * args.column_stride];
        }
        const float mean = ordered_row_sum(values, args.width, lane) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = values[col] - mean;
            if (centered) centered[col] = value;
            values[col] = value * value;
        }
        const float variance = ordered_row_sum(values, args.width, lane) / (float)args.width;
        const float deviation = sqrtf(variance + args.epsilon);
        if (lane == 0 && args.deviation) args.deviation[row] = deviation;
        for (sm_index col = lane; col < args.width; col += 32) {
            float value = (centered ? centered[col] : input[col * args.column_stride] - mean) / deviation;
            if (args.weight) value *= args.weight[col];
            if (args.bias) value += args.bias[col];
            output[col] = value;
        }
    }
}

extern "C" __global__ void sm_layer_norm_wide_forward(sm_layer_norm args)
{
    __shared__ float scratch[4][512];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.row_stride;
        float *centered = args.centered ? args.centered + row * args.width : nullptr;
        float *output = args.output + row * args.width;
        double sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = input[col * args.column_stride];
            values[col] = value;
            sum += value;
        }
        const float mean = warp_row_sum(sum) / (float)args.width;
        double squares = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = values[col] - mean;
            values[col] = value;
            if (centered) centered[col] = value;
            squares += (float)(value * value);
        }
        const float variance = warp_row_sum(squares) / (float)args.width;
        const float deviation = sqrtf(variance + args.epsilon);
        if (lane == 0) {
            if (args.deviation) args.deviation[row] = deviation;
            if (args.mean) args.mean[row] = mean;
        }
        for (sm_index col = lane; col < args.width; col += 32) {
            float value = values[col] / deviation;
            if (args.weight) value *= args.weight[col];
            if (args.bias) value += args.bias[col];
            output[col] = value;
        }
    }
}

extern "C" __global__ void sm_layer_norm_wide_backward(sm_layer_norm args)
{
    __shared__ float scratch[4][512];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *gradient = args.input + row * args.row_stride;
        const float *row_values = (args.original ? args.original : args.centered) + row * args.width;
        const float mean = args.mean ? args.mean[row] : 0.0f;
        float *output = args.output + row * args.width;
        const float deviation = args.deviation[row];
        double divisor_sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float direct = gradient[col * args.column_stride] / deviation;
            const float centered = args.original ? row_values[col] - mean : row_values[col];
            values[col] = direct;
            divisor_sum += (float)(-direct * (centered / deviation));
        }
        const float divisor_grad = warp_row_sum(divisor_sum);
        const float square_grad = (divisor_grad / (2 * deviation)) / (float)args.width;
        double correction_sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float centered = args.original ? row_values[col] - mean : row_values[col];
            const float term = square_grad * centered;
            const float corrected = values[col] + (term + term);
            values[col] = corrected;
            correction_sum += corrected;
        }
        const float mean_grad = warp_row_sum(correction_sum) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) output[col] = values[col] - mean_grad;
    }
}

extern "C" __global__ void sm_rms_norm_forward(sm_rms_norm args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
        float *output = args.output + row * args.width;
        double sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = input[col];
            sum += (float)(value * value);
        }
        const float mean = warp_row_sum(sum) / (float)args.width;
        const float deviation = sqrtf(mean + args.epsilon);
        const float inverse = 1.0f / deviation;
        if (lane == 0 && args.inv) args.inv[row] = inverse;
        for (sm_index col = lane; col < args.width; col += 32) {
            float value = input[col] * inverse;
            if (args.weight) value *= args.weight[col];
            output[col] = value;
        }
    }
}

extern "C" __global__ void sm_rms_norm_backward(sm_rms_norm args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
        const float *gradient = args.gradient + row * args.width;
        float *output = args.output + row * args.width;
        double dot = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float g = gradient[col];
            const float w = args.weight ? args.weight[col] : 1.0f;
            dot += (float)((g * w) * input[col]);
        }
        const float value = warp_row_sum(dot);
        const float inverse = args.inv[row];
        const float coefficient = ((value * inverse) * inverse * inverse) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float g = gradient[col];
            const float w = args.weight ? args.weight[col] : 1.0f;
            output[col] = (g * w) * inverse - input[col] * coefficient;
        }
    }
}

extern "C" __global__ void sm_rms_norm_weight_backward(sm_rms_norm args)
{
    SM_GRID_LOOP(column, args.width) {
        double total = 0;
        for (sm_index row = 0; row < args.rows; ++row) {
            const sm_index index = row * args.width + column;
            const float normalized = args.input[index] * args.inv[row];
            total += (float)(args.gradient[index] * normalized);
        }
        args.dweight[column] = (float)total;
    }
}

extern "C" __global__ void sm_layer_norm_weight_backward(sm_layer_norm args)
{
    SM_GRID_LOOP(column, args.width) {
        double weight_total = 0, bias_total = 0;
        for (sm_index row = 0; row < args.rows; ++row) {
            const sm_index index = row * args.width + column;
            const float g = args.input[index];
            const float centered = args.centered[index];
            bias_total += g;
            weight_total += g * (centered / args.deviation[row]);
        }
        args.output[column] = (float)weight_total;
        if (args.dbias) args.dbias[column] = (float)bias_total;
    }
}

extern "C" __global__ void sm_rope_apply_kernel(const __grid_constant__ sm_rope_apply args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index pair = i % args.half;
        sm_index rest = i / args.half;
        const sm_index time_index = rest % args.time;
        rest /= args.time;
        const sm_index head_index = rest % args.heads;
        const sm_index batch_index = rest / args.heads;
        const sm_index table_index = args.table_offset
            + (args.explicit_table ? batch_index * args.table_batch_stride : 0)
            + time_index * args.table_time_stride;
        const float cosine = args.tables[table_index + pair];
        const float sine = args.tables[table_index + args.half + pair];
        const sm_index depth_left = args.interleaved ? 2 * pair : pair;
        const sm_index depth_right = args.interleaved ? 2 * pair + 1 : pair + args.half;
        const sm_index output_base = ((batch_index * args.heads + head_index) * args.time + time_index) * args.width;
        void *output = (unsigned char *)args.output
            + output_base * (args.output_bfloat16 && !args.backward ? 2 : 4);
        if (!args.backward) {
            const sm_index input_base = args.input_offset + batch_index * args.input_batch_stride
                + head_index * args.input_head_stride + time_index * args.input_time_stride;
            const sm_index left_index = input_base + depth_left * args.input_depth_stride;
            const sm_index right_index = input_base + depth_right * args.input_depth_stride;
            const float left = args.input_bfloat16
                ? decode_bfloat16(((const unsigned short *)args.input)[left_index])
                : ((const float *)args.input)[left_index];
            const float right = args.input_bfloat16
                ? decode_bfloat16(((const unsigned short *)args.input)[right_index])
                : ((const float *)args.input)[right_index];
            const float left_value = left * cosine - right * sine;
            const float right_value = right * cosine + left * sine;
            if (args.output_bfloat16) {
                ((unsigned short *)output)[depth_left] = encode_bfloat16(left_value);
                ((unsigned short *)output)[depth_right] = encode_bfloat16(right_value);
            } else {
                ((float *)output)[depth_left] = left_value;
                ((float *)output)[depth_right] = right_value;
            }
        } else {
            const float *gradient = args.gradient + output_base;
            const float left_gradient = gradient[depth_left];
            const float right_gradient = gradient[depth_right];
            const float left_value = left_gradient * cosine + right_gradient * sine;
            const float right_value = right_gradient * cosine - left_gradient * sine;
            ((float *)output)[depth_left] = left_value;
            ((float *)output)[depth_right] = right_value;
        }
    }
}

extern "C" __global__ void sm_layer_norm_affine_backward(sm_layer_norm args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *gradient = args.input + row * args.row_stride;
        const float *centered = args.centered + row * args.width;
        float *output = args.output + row * args.width;
        const float deviation = args.deviation[row];
        for (sm_index col = lane; col < args.width; col += 32) {
            const float direct = (gradient[col * args.column_stride] * args.weight[col]) / deviation;
            output[col] = direct;
            values[col] = -direct * (centered[col] / deviation);
        }
        const float divisor_grad = ordered_row_sum(values, args.width, lane);
        const float square_grad = (divisor_grad / (2 * deviation)) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float term = square_grad * centered[col];
            values[col] = output[col] + (term + term);
        }
        const float mean_grad = ordered_row_sum(values, args.width, lane) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) output[col] = values[col] - mean_grad;
    }
}

extern "C" __global__ void sm_layer_norm_affine_wide_backward(sm_layer_norm args)
{
    __shared__ float scratch[4][512];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *gradient = args.input + row * args.row_stride;
        const float *centered = args.centered + row * args.width;
        float *output = args.output + row * args.width;
        const float deviation = args.deviation[row];
        double divisor_sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float direct = (gradient[col * args.column_stride] * args.weight[col]) / deviation;
            values[col] = direct;
            divisor_sum += (float)(-direct * (centered[col] / deviation));
        }
        const float divisor_grad = warp_row_sum(divisor_sum);
        const float square_grad = (divisor_grad / (2 * deviation)) / (float)args.width;
        double correction_sum = 0;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float term = square_grad * centered[col];
            const float corrected = values[col] + (term + term);
            values[col] = corrected;
            correction_sum += corrected;
        }
        const float mean_grad = warp_row_sum(correction_sum) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) output[col] = values[col] - mean_grad;
    }
}

extern "C" __global__ void sm_layer_norm_backward(sm_layer_norm args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *gradient = args.input + row * args.row_stride;
        const float *centered = args.centered + row * args.width;
        float *output = args.output + row * args.width;
        const float deviation = args.deviation[row];
        for (sm_index col = lane; col < args.width; col += 32) {
            const float direct = gradient[col * args.column_stride] / deviation;
            output[col] = direct;
            values[col] = -direct * (centered[col] / deviation);
        }
        const float divisor_grad = ordered_row_sum(values, args.width, lane);
        const float square_grad = (divisor_grad / (2 * deviation)) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float term = square_grad * centered[col];
            values[col] = output[col] + (term + term);
        }
        const float mean_grad = ordered_row_sum(values, args.width, lane) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] = values[col] - mean_grad;
        }
    }
}

]==]
