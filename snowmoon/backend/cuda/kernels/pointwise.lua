-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[__device__ double dropout_load(const void *input, sm_index index, int float64)
{
    return float64 ? ((const double *)input)[index] : (double)((const float *)input)[index];
}

__device__ void dropout_store(void *output, sm_index index, double value, int float64)
{
    if (float64) ((double *)output)[index] = value;
    else ((float *)output)[index] = (float)value;
}

extern "C" __global__ void sm_dropout_kernel(const __grid_constant__ sm_dropout args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
        const double value = dropout_keep(i, args.seed, args.threshold)
            ? dropout_load(args.input, offset, args.float64) * args.scale : 0.0;
        dropout_store(args.output, i, value, args.float64);
    }
}

extern "C" __global__ void sm_philox_dropout_kernel(const __grid_constant__ sm_dropout args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(block, (args.count + 3) / 4) {
        const uint4 bits = philox_block(args.random_offset + block, args.key_low, args.key_high, 0, 5);
        const unsigned int words[] = { bits.x, bits.y, bits.z, bits.w };
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const sm_index i = block * 4 + lane;
            if (i < args.count) {
                const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
                const double value = words[lane] >= args.threshold
                    ? dropout_load(args.input, offset, args.float64) * args.scale : 0.0;
                dropout_store(args.output, i, value, args.float64);
            }
        }
    }
}

extern "C" __global__ void sm_pointwise_kernel(const __grid_constant__ sm_pointwise args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const double a = args.boolean_mask
            ? ((const unsigned char *)args.a.data)[args.a.offset + position(i, shape, shape + rank, rank)]
            : read(args.a, shape, shape + rank, rank, i);
        const double b = read(args.b, shape, shape + 2 * rank, rank, i);
        const float value = args.operation == op_where
            ? (a != 0 ? b : read(args.c, shape, shape + 3 * rank, rank, i))
            : args.operation == op_add3
                ? a + b + read(args.c, shape, shape + 3 * rank, rank, i)
                : calculate(args.operation, a, b);
        if (args.output_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16(value);
        else if (args.output_float16) ((unsigned short *)args.output)[i] = encode_float16(value);
        else ((float *)args.output)[i] = value;
    }
}

__device__ double read_double(sm_double_input input, const sm_index *shape,
                              const sm_index *strides, sm_index rank, sm_index i)
{
    return input.data ? ((const double *)input.data)[input.offset + position(i, shape, strides, rank)] : input.scalar;
}

extern "C" __global__ void sm_double_pointwise_kernel(const __grid_constant__ sm_double_pointwise args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const double a = args.boolean_mask
            ? ((const unsigned char *)args.a.data)[args.a.offset + position(i, shape, shape + rank, rank)]
            : read_double(args.a, shape, shape + rank, rank, i);
        if (args.operation == op_where) {
            args.output[i] = a != 0 ? read_double(args.b, shape, shape + 2 * rank, rank, i)
                                    : read_double(args.c, shape, shape + 3 * rank, rank, i);
        } else {
            args.output[i] = calculate(args.operation, a, read_double(args.b, shape, shape + 2 * rank, rank, i));
        }
    }
}

__device__ double read_flat(sm_input input, sm_index i)
{
    return input.data ? input.data[input.offset + i] : input.scalar;
}

extern "C" __global__ void sm_flat_pointwise_kernel(sm_flat_pointwise args)
{
    SM_GRID_LOOP(i, args.count) {
        const double a = read_flat(args.a, i);
        if (args.operation == op_where) {
            args.output[i] = a != 0 ? read_flat(args.b, i) : read_flat(args.c, i);
        } else if (args.operation == op_add3) {
            args.output[i] = a + read_flat(args.b, i) + read_flat(args.c, i);
        } else {
            args.output[i] = calculate(args.operation, a, read_flat(args.b, i));
        }
    }
}

__device__ double read_matrix(sm_matrix_input input, sm_index row, sm_index column)
{
    const sm_input value = input.value;
    return value.data ? value.data[value.offset + row * input.row_stride + column * input.column_stride]
                      : value.scalar;
}

__device__ float activation_input(const sm_activation &args, sm_index i)
{
    return args.input_bfloat16 ? decode_bfloat16(((const unsigned short *)args.input)[i])
                               : ((const float *)args.input)[i];
}

extern "C" __global__ void sm_gelu_forward(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = activation_input(args, i);
        const float z = x / 1.41421356237f;
        const float value = x * (0.5f + 0.5f * erff(z));
        if (args.output_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16(value);
        else ((float *)args.output)[i] = value;
    }
}

extern "C" __global__ void sm_gelu_tanh_forward(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = activation_input(args, i);
        const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        const float value = 0.5f * x * (1.0f + tanhf(inner));
        if (args.output_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16(value);
        else ((float *)args.output)[i] = value;
    }
}

extern "C" __global__ void sm_gelu_tanh_backward(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = activation_input(args, i), g = args.gradient[i];
        const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        const float value = tanhf(inner);
        const float slope = 0.5f * (1.0f + value)
            + (0.5f * x) * (1.0f - value * value) * 0.7978845608028654f
                * (1.0f + 0.134145f * x * x);
        ((float *)args.output)[i] = g * slope;
    }
}

extern "C" __global__ void sm_gelu_backward(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = activation_input(args, i), g = args.gradient[i];
        const float z = x / 1.41421356237f;
        const float direct = g * (0.5f + 0.5f * erff(z));
        const float through_erf = ((g * x) * 0.5f) * 1.12837916710f;
        ((float *)args.output)[i] = direct + (through_erf * expf(-(z * z))) / 1.41421356237f;
    }
}

extern "C" __global__ void sm_swiglu_forward(const __grid_constant__ sm_swiglu args)
{
    SM_GRID_LOOP(i, args.count) {
        const float gate = args.input_bfloat16
            ? decode_bfloat16(((const unsigned short *)args.gate)[i]) : ((const float *)args.gate)[i];
        const float up = args.input_bfloat16
            ? decode_bfloat16(((const unsigned short *)args.up)[i]) : ((const float *)args.up)[i];
        const float activated = (float)silu(gate);
        const float value = activated * up;
        if (args.output_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16(value);
        else ((float *)args.output)[i] = value;
    }
}

extern "C" __global__ void sm_swiglu_backward(const __grid_constant__ sm_swiglu args)
{
    SM_GRID_LOOP(i, args.count) {
        const float gate = args.input_bfloat16
            ? decode_bfloat16(((const unsigned short *)args.gate)[i]) : ((const float *)args.gate)[i];
        const float up = args.input_bfloat16
            ? decode_bfloat16(((const unsigned short *)args.up)[i]) : ((const float *)args.up)[i];
        const float activated = (float)silu(gate);
        const float upstream = args.gradient[i];
        const float gate_gradient = upstream * up;
        ((float *)args.output)[i] = (float)silu_backward(gate_gradient, gate);
        if (args.up_gradient) args.up_gradient[i] = upstream * activated;
    }
}

extern "C" __global__ void sm_silu_bfloat16(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        ((unsigned short *)args.output)[i] = encode_bfloat16((float)silu(activation_input(args, i)));
    }
}

extern "C" __global__ void sm_silu_backward_bfloat16(sm_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        ((float *)args.output)[i] = silu_backward(args.gradient[i], activation_input(args, i));
    }
}

extern "C" __global__ void sm_matrix_pointwise_kernel(sm_matrix_pointwise args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index row = i / args.width;
        const sm_index column = i - row * args.width;
        const double a = read_matrix(args.a, row, column);
        if (args.operation == op_where) {
            args.output[i] = a != 0 ? read_matrix(args.b, row, column) : read_matrix(args.c, row, column);
        } else if (args.operation == op_add3) {
            args.output[i] = a + read_matrix(args.b, row, column) + read_matrix(args.c, row, column);
        } else {
            args.output[i] = calculate(args.operation, a, read_matrix(args.b, row, column));
        }
    }
}

__device__ double read_tensor(sm_strided_input input, sm_index a, sm_index b, sm_index c, sm_index d)
{
    const sm_input value = input.value;
    if (!value.data) return value.scalar;
    const sm_index offset = value.offset + a * input.strides[0] + b * input.strides[1]
        + c * input.strides[2] + d * input.strides[3];
    return value.data[offset];
}

extern "C" __global__ void sm_tensor_pointwise_kernel(sm_tensor_pointwise args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index outer = i / args.shape[3];
        const sm_index middle = outer / args.shape[2];
        const sm_index a = middle / args.shape[1];
        const sm_index b = middle - a * args.shape[1];
        const sm_index c = outer - middle * args.shape[2];
        const sm_index d = i - outer * args.shape[3];
        const double x = read_tensor(args.a, a, b, c, d);
        if (args.operation == op_where) {
            args.output[i] = x != 0 ? read_tensor(args.b, a, b, c, d) : read_tensor(args.c, a, b, c, d);
        } else if (args.operation == op_add3) {
            args.output[i] = x + read_tensor(args.b, a, b, c, d) + read_tensor(args.c, a, b, c, d);
        } else {
            args.output[i] = calculate(args.operation, x, read_tensor(args.b, a, b, c, d));
        }
    }
}


__device__ float fused_activation_input(const sm_fused_activation &args, sm_index i)
{
    return args.input_bfloat16
        ? decode_bfloat16(((const unsigned short *)args.input)[i])
        : ((const float *)args.input)[i];
}

extern "C" __global__ void sm_fused_activation_forward(const __grid_constant__ sm_fused_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = fused_activation_input(args, i);
        float value;
        if (args.kind == 1) {
            value = x <= 0.0f ? 0.0f : x;
        } else if (args.kind == 2) {
            value = x < 0.0f ? (float)((double)x * (double)args.alpha) : x;
        } else if (args.kind == 3 || args.kind == 4) {
            if (x < 0.0f) {
                const float exponential = (float)exp((double)x);
                const float difference = (float)((double)exponential - 1.0);
                const float curve = (float)((double)args.alpha * (double)difference);
                if (args.kind == 3) value = curve;
                else value = (float)((double)1.0507009873554805f * (double)curve);
            } else if (args.kind == 3) {
                value = x;
            } else {
                value = (float)((double)1.0507009873554805f * (double)x);
            }
        } else if (args.kind == 5) {
            const double tail = exp(-fabs((double)x));
            value = (float)(x >= 0.0f ? 1.0 / (1.0 + tail) : tail / (1.0 + tail));
        } else if (args.kind == 6) {
            value = (float)tanh((double)x);
        } else {
            value = x;
        }
        if (args.output_bfloat16) ((unsigned short *)args.output)[i] = encode_bfloat16(value);
        else ((float *)args.output)[i] = value;
    }
}

extern "C" __global__ void sm_fused_activation_backward(const __grid_constant__ sm_fused_activation args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = fused_activation_input(args, i);
        const float g = args.gradient[i];
        float dx;
        if (args.kind == 1) {
            dx = x <= 0.0f ? 0.0f : g;
        } else if (args.kind == 2) {
            dx = x < 0.0f ? (float)((double)g * (double)args.alpha) : g;
        } else if (args.kind == 3 || args.kind == 4) {
            const float base = args.kind == 3 ? g
                : (float)((double)g * (double)1.0507009873554805f);
            if (x < 0.0f) {
                const float exponential = (float)exp((double)x);
                const float scaled = (float)((double)base * (double)args.alpha);
                dx = (float)((double)scaled * (double)exponential);
            } else {
                dx = base;
            }
        } else if (args.kind == 5) {
            const double tail = exp(-fabs((double)x));
            const double denominator = 1.0 + tail;
            dx = (float)((double)g * (tail / (denominator * denominator)));
        } else if (args.kind == 6) {
            const float output = (float)tanh((double)x);
            const float square = (float)((double)output * (double)output);
            const float factor = (float)(1.0 - (double)square);
            dx = (float)((double)g * (double)factor);
        } else {
            dx = g;
        }
        args.input_gradient[i] = dx;
    }
}
]==]
