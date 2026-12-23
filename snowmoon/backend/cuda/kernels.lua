-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local order = require("snowmoon.backend.cuda.order_source")
local classification = require("snowmoon.backend.cuda.classification_source")
local nonzero = require("snowmoon.backend.cuda.nonzero_source")

local operations = { "identity", "add", "sub", "mul", "div", "pow", "maximum", "minimum",
    "neg", "exp", "log", "sqrt", "abs", "tanh", "eq", "lt", "le", "where", "erf", "silu", "silu_backward",
    "log1p", "logaddexp", "weighted_log_probability", "expm1", "sigmoid", "sigmoid_backward", "softplus" }
local codes, names = {}, {}
for index, name in ipairs(operations) do
    codes[name], names[index] = index - 1, "op_" .. name
end

-- The driver copies this struct by value. LuaJIT and NVRTC use these same declarations.
local max_fused_inputs = 25
local declarations = ([[
typedef unsigned long long sm_index;
typedef struct { const float *data; sm_index offset; float scalar; } sm_input;
typedef struct {
    void *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input a, b, c;
    int operation, boolean_mask, output_bfloat16, output_float16;
    sm_index inline_metadata[32];
} sm_pointwise;
typedef struct { const void *data; sm_index offset; double scalar; } sm_double_input;
typedef struct {
    double *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_double_input a, b, c;
    int operation, boolean_mask;
    sm_index inline_metadata[32];
} sm_double_pointwise;
typedef struct {
    float *output;
    sm_index count;
    sm_input a, b, c;
    int operation;
} sm_flat_pointwise;
typedef struct {
    sm_input value;
    sm_index row_stride, column_stride;
} sm_matrix_input;
typedef struct {
    float *output;
    sm_index count, width;
    sm_matrix_input a, b, c;
    int operation;
} sm_matrix_pointwise;
typedef struct {
    void *output;
    const void *input;
    const float *gradient;
    sm_index count;
    int input_bfloat16, output_bfloat16;
} sm_activation;
typedef struct {
    sm_input value;
    sm_index strides[4];
} sm_strided_input;
typedef struct {
    float *output;
    sm_index count, shape[4];
    sm_strided_input a, b, c;
    int operation;
} sm_tensor_pointwise;
typedef struct {
    float *destination;
    const float *source;
    sm_index count, rank;
    sm_index shape[4], destination_strides[4], source_strides[4];
} sm_gradient_slice;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    int *invalid;
    sm_index count, rank;
    float reciprocal;
    sm_index inline_metadata[16];
} sm_grad_scale;
typedef struct {
    float *output;
    const float *input, *scales;
    const unsigned int *packed;
    const sm_index *metadata;
    sm_index count, rank, features, outputs, words, groups, group_size, input_stride;
    sm_index inline_metadata[16];
} sm_quantized_linear;
typedef struct {
    float *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input inputs[%d];
} sm_fused_pointwise;
typedef struct {
    float *parameter, *first, *second;
    const float *gradient;
    sm_index count;
    float beta1, beta2, one_minus_beta1, one_minus_beta2;
    float first_correction, second_correction, eps, lr, decay;
    int initialize;
} sm_adamw;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_rank, reduction_count, offset;
    int maximum;
    sm_index inline_metadata[16];
} sm_reduction;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_rank, reduction_count, offset;
    int input_type, output_type;
    int minimum, indices;
    sm_index inline_metadata[16];
} sm_typed_reduction;
typedef struct {
    sm_typed_reduction reduction;
    const void *gradient;
    sm_index inner;
    double divisor;
    int standard_deviation;
} sm_statistical_reduction;
typedef struct {
    sm_typed_reduction reduction;
    sm_index inner;
    int reverse;
} sm_cumulative_sum;
typedef struct {
    float *output;
    const float *input;
    sm_index count, reduction_count, output_stride, reduction_stride;
    int maximum;
} sm_contiguous_reduction;
typedef struct {
    float *output;
    const void *patches;
    sm_index count, height, width, channels, in_h, in_w, kernel_h, kernel_w;
    sm_index stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, patch_strides[6];
    int input_type;
} sm_fold2d;
typedef struct {
    float *output;
    const float *input;
    double *partials;
    sm_index count, blocks;
} sm_sum_all;
typedef struct {
    const float *input;
    float *output;
    double *partials;
    const sm_index *metadata;
    sm_index count, rank;
    double factor;
    int inplace;
    sm_index inline_metadata[16];
} sm_grad_clip;
typedef struct {
    const double *partials;
    double *result;
    sm_index count;
} sm_grad_norm_finish;
typedef struct {
    float *loss, *logits_gradient, *targets_gradient;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input inputs[5];
    sm_index inline_metadata[48];
} sm_binary_cross_entropy;
typedef struct {
    float *output;
    const float *gradient, *operand;
    sm_index count, extent;
    sm_index gradient_output_stride, gradient_reduce_stride;
    sm_index operand_output_stride, operand_reduce_stride;
} sm_mul_sum;
typedef struct {
    float *output;
    const float *input;
    double *partials;
    sm_index rows, columns, row_tiles, column_tiles, tile_rows;
} sm_column_sum;
typedef struct {
    float *output, *centered, *deviation, *mean;
    const float *input, *original;
    sm_index rows, width, row_stride, column_stride;
    float epsilon;
} sm_layer_norm;
typedef struct {
    float *output, *stats;
    const float *scores, *upstream;
    const void *labels;
    sm_index rows, classes, upstream_stride;
    int index64;
    int *invalid;
} sm_cross_entropy;
typedef struct {
    void *output;
    const void *labels;
    const void *mask;
    sm_index rows, label_stride, mask_stride;
    long long ignore_index;
    int has_ignore, index64, flags, mask_bool;
} sm_cross_entropy_targets;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index rows, rank, width, input_stride, output_stride, offset;
} sm_softmax;
typedef struct {
    void *output;
    float *weights, *stats;
    const float *input, *gradient;
    sm_index rows, width, rank;
    sm_index shape[4], strides[4];
    float divisor;
    unsigned int dropout_seed, dropout_threshold;
    float dropout_scale;
    int output_bfloat16;
} sm_softmax_rows;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int source_type, target_type, scatter;
    sm_index inline_metadata[16];
} sm_copy;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index count, rank;
    unsigned int threshold, seed;
    float scale;
    sm_index random_offset;
    unsigned int key_low, key_high;
    sm_index inline_metadata[16];
} sm_dropout;
typedef struct {
    float *output;
    sm_index count, offset;
    unsigned int key_low, key_high;
} sm_random;
typedef struct {
    void *output;
    sm_index count, offset, first, width, threshold;
    unsigned int key_low, key_high;
    int index64;
} sm_random_integer;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, offset, rank, width, stride, samples;
    unsigned int key_low, key_high;
    int input_type, index64;
    int *invalid;
    sm_index inline_metadata[16];
} sm_random_distribution;
typedef struct {
    float *output;
    const void *positions;
    sm_index count, width, time, input_offset, batch_stride, time_stride;
    long long position_offset;
    float base;
    int index64;
} sm_rope_tables;
typedef struct {
    void *output;
    const void *left, *right;
    const sm_index *metadata;
    sm_index count, rank, rows, inner, columns;
    sm_index left_offset, left_row_stride, left_inner_stride;
    sm_index right_offset, right_inner_stride, right_column_stride;
    int bfloat16, float64, float16;
} sm_matmul;
typedef struct {
    float *output;
    const float *values;
    const void *indices;
    const sm_index *metadata;
    sm_index count, rank, width, classes, columns;
    sm_index index_offset, value_offset, row_stride, column_stride;
    int by_row, zero_padding, index64;
    int *invalid;
    sm_index *heads, *links;
    const sm_index *token_bags;
    const float *token_scales;
    sm_index inline_metadata[25];
} sm_indexed;
typedef struct {
    float *output, *sample_gradient, *token_scales;
    sm_index *token_bags;
    const float *weight, *samples, *gradient;
    const void *ids, *offsets;
    int *invalid;
    sm_index bags, tokens, width, classes, id_stride, offset_stride, sample_stride;
    sm_index weight_row_stride, weight_column_stride, grad_row_stride, grad_column_stride;
    int id64, offset64, mean, zero_padding;
} sm_embedding_bag;
typedef struct {
    void *output;
    const void *values, *indices;
    const sm_index *metadata;
    sm_index count, rank, extent, axis_stride;
    int index64, value_bytes;
    int *status;
    unsigned int *written;
    sm_index *heads, *links;
    sm_index output_count;
    sm_index inline_metadata[32];
} sm_axis_index;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int source_type, target_type;
    int *invalid;
    sm_index inline_metadata[24];
} sm_concat_copy;
typedef struct {
    unsigned char *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int input_type, operation;
    sm_index inline_metadata[16];
} sm_predicate;
typedef struct {
    unsigned char *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_count, reduction_rank;
    int input_type, all;
    sm_index inline_metadata[32];
} sm_boolean_reduce;
]]):format(max_fused_inputs)

local pointwise_helpers = [[
__device__ sm_index position(sm_index index, const sm_index *shape, const sm_index *strides, sm_index rank)
{
    sm_index offset = 0;
    while (rank > 0) {
        --rank;
        offset += (index % shape[rank]) * strides[rank];
        index /= shape[rank];
    }
    return offset;
}

__device__ double read(sm_input input, const sm_index *shape, const sm_index *strides, sm_index rank, sm_index i)
{
    return input.data ? input.data[input.offset + position(i, shape, strides, rank)] : input.scalar;
}

__device__ double silu(double x)
{
    if (x >= 0.0) return x / (1.0 + exp(-x));
    const double half = exp(x / 2.0);
    return (x * half) * half / (1.0 + half * half);
}

__device__ double silu_backward(double dy, double x)
{
    if (x >= 0.0) {
        const double exponential = exp(-x);
        const double denominator = 1.0 + exponential;
        return dy * ((1.0 + x * exponential / denominator) / denominator);
    }
    const double half = exp(x / 2.0);
    const double denominator = 1.0 + half * half;
    return dy * (((1.0 + x / denominator) * half) * half / denominator);
}

__device__ double calculate(int operation, double a, double b)
{
    switch (operation) {
    case op_add: return a + b;
    case op_sub: return a - b;
    case op_mul: return a * b;
    case op_div: return a / b;
    case op_pow: return pow(a, b);
    case op_maximum: return (a != a || a >= b) ? a : b;
    case op_minimum: return (a != a || a <= b) ? a : b;
    case op_neg: return -a;
    case op_exp: return exp(a);
    case op_log: return log(a);
    case op_log1p: return log1p(a);
    case op_expm1: return expm1(a);
    case op_logaddexp:
        if (isnan(a) || isnan(b)) return a + b;
        if (a == b && isinf(a)) return a;
        return fmax(a, b) + log1p(exp(-fabs(a - b)));
    case op_weighted_log_probability: return (a == 0.0 && isinf(b) && b < 0.0) ? 0.0 : a * b;
    case op_sqrt: return sqrt(a);
    case op_abs: return fabs(a);
    case op_tanh: return tanh(a);
    case op_erf: return erf(a);
    case op_silu: return silu(a);
    case op_silu_backward: return silu_backward(a, b);
    case op_sigmoid: {
        const double tail = exp(-fabs(a));
        return a >= 0.0 ? 1.0 / (1.0 + tail) : tail / (1.0 + tail);
    }
    case op_sigmoid_backward: {
        const double tail = exp(-fabs(b));
        const double denominator = 1.0 + tail;
        return a * (tail / (denominator * denominator));
    }
    case op_softplus: return (a > 0.0 ? a : 0.0) + log1p(exp(-fabs(a)));
    case op_eq: return a == b;
    case op_lt: return a < b;
    case op_le: return a <= b;
    default: return a;
    }
}

#define SM_GRID_LOOP(i, count) \
    for (sm_index i = (sm_index)blockIdx.x * blockDim.x + threadIdx.x; \
         i < (count); i += (sm_index)gridDim.x * blockDim.x)
]]

local bfloat16_helpers = [=[
__device__ unsigned short encode_bfloat16(float value)
{
    const unsigned int bits = __float_as_uint(value);
    const unsigned int high = bits >> 16;
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return (unsigned short)(high | 0x40U);
    }
    return (unsigned short)((bits + 0x7fffU + (high & 1U)) >> 16);
}

__device__ unsigned short encode_float16(double value)
{
    unsigned short bits;
    asm("cvt.rn.f16.f64 %0, %1;" : "=h"(bits) : "d"(value));
    return bits;
}

__device__ float decode_float16(unsigned short bits)
{
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ float decode_bfloat16(unsigned short bits)
{
    return __uint_as_float((unsigned int)bits << 16);
}

]=]

local dropout_helper = [=[
__device__ bool dropout_keep(sm_index index, unsigned int seed, unsigned int threshold)
{
    unsigned int value = (unsigned int)index + seed;
    value = (value ^ (value >> 16)) * 0x9e37u;
    value = (value ^ (value >> 15)) * 0x85ebu;
    value ^= value >> 16;
    return value >= threshold;
}

]=]

local kernels = [=[
template <int Bits>
__device__ void quantized_linear(const sm_quantized_linear &args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const int lane = threadIdx.x % 32;
    const sm_index warp = ((sm_index)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const sm_index warp_count = (sm_index)gridDim.x * blockDim.x / 32;
    constexpr int per_word = 32 / Bits, codes = 1 << Bits;
    for (sm_index i = warp; i < args.count; i += warp_count) {
        const sm_index row = i % args.outputs;
        const sm_index base = position(i / args.outputs, shape, shape + args.rank, args.rank);
        const unsigned int *words = args.packed + row * args.words;
        const float *scales = args.scales + row * args.groups;
        float sum = 0;
        for (sm_index group = 0; group < args.groups; ++group) {
            const sm_index first = group * args.group_size;
            const sm_index stop = args.features < first + args.group_size ? args.features : first + args.group_size;
            const float scale = scales[group];
            for (sm_index k = first + lane; k < stop; k += 32) {
                const unsigned int word = words[k / per_word];
                const int code = (word >> ((k % per_word) * Bits)) & (codes - 1);
                const int weight = code >= codes / 2 ? code - codes : code;
                sum = fmaf(args.input[base + k * args.input_stride], (float)weight * scale, sum);
            }
        }
        for (int step = 16; step > 0; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) args.output[i] = sum;
    }
}

extern "C" __global__ void sm_linear_int4(const __grid_constant__ sm_quantized_linear args)
{
    quantized_linear<4>(args);
}

extern "C" __global__ void sm_linear_int8(const __grid_constant__ sm_quantized_linear args)
{
    quantized_linear<8>(args);
}

extern "C" __global__ void sm_unscale_grad_kernel(const __grid_constant__ sm_grad_scale args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    bool invalid = false;
    SM_GRID_LOOP(i, args.count) {
        const sm_index from = position(i, shape, shape + args.rank, args.rank);
        const float value = args.input[from] * args.reciprocal;
        args.output[i] = value;
        invalid |= !isfinite(value);
    }
    if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicExch(args.invalid, 1);
}

extern "C" __global__ void sm_adamw_kernel(sm_adamw args)
{
    SM_GRID_LOOP(i, args.count) {
        const float weight = args.parameter[i];
        const float gradient = args.gradient[i];
        float first = args.one_minus_beta1 * gradient;
        float second = args.one_minus_beta2 * (gradient * gradient);
        if (!args.initialize) {
            first = args.beta1 * args.first[i] + first;
            second = args.beta2 * args.second[i] + second;
        }
        const float corrected_first = first / args.first_correction;
        const float corrected_second = second / args.second_correction;
        const float direction = corrected_first / (sqrtf(corrected_second) + args.eps);
        const float delta = args.lr * direction + args.decay * weight;
        args.parameter[i] = weight - delta;
        args.first[i] = first;
        args.second[i] = second;
    }
}

__device__ long long read_index(const void *data, sm_index offset, int index64)
{
    return index64 ? ((const long long *)data)[offset] : ((const int *)data)[offset];
}

__device__ sm_index checked_class(long long label, sm_index classes)
{
    return label >= 1 && (sm_index)label <= classes ? (sm_index)label : 0;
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
            args.output[i] = 0.0f;
        } else if (label == 0) {
            if (args.invalid) atomicExch(args.invalid, 1);
            else args.output[i] = __int_as_float(0x7fc00000);
        } else {
            const sm_index row = args.by_row ? item : label - 1;
            const sm_index column = args.by_row ? label - 1 : i % args.width;
            args.output[i] = args.values[args.value_offset + row * args.row_stride + column * args.column_stride];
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
        args.output[item * args.columns + label - 1] = args.values[offset];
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
    const float value = args.values[args.value_offset + bag * args.row_stride + channel];
    return args.token_scales ? value * args.token_scales[item] : value;
}

extern "C" __global__ void sm_embedding_gradient_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    const sm_index *gradient_strides = shape + 2 * args.rank;
    SM_GRID_LOOP(i, args.classes * args.width) {
        const sm_index row = i / args.width;
        const sm_index channel = (i % args.width) * args.column_stride;
        float total = 0;
        for (sm_index item = args.heads[row]; item != 0; item = args.links[item - 1]) {
            if (args.token_bags) total += embedding_gradient_value(args, item - 1, channel);
            else {
                const sm_index offset = position(item - 1, shape, gradient_strides, args.rank);
                total += args.values[args.value_offset + offset + channel];
            }
        }
        args.output[i] = total;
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

        for (sm_index column = threadIdx.x; column < args.width; column += blockDim.x) {
            const sm_index channel = column * args.column_stride;
            const sm_index base = args.value_offset + channel;
            float total = 0;
            for (unsigned int item = 0; item < matches; ++item) {
                total += args.token_bags ? embedding_gradient_value(args, offsets[item], channel)
                                         : args.values[base + offsets[item]];
            }
            args.output[row * args.width + column] = total;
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
            const double value = args.weight[(id - 1) * args.weight_row_stride + column];
            total += args.samples ? value * args.samples[item * args.sample_stride] : value;
            ++count;
        }
        args.output[i] = args.mean && count > 0 ? total / count : total;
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
            if (args.token_bags) args.token_bags[item] = bag;
            if (args.token_scales) {
                args.token_scales[item] = args.samples ? args.samples[item * args.sample_stride] : mean_scale;
            }
            if (args.sample_gradient) {
                const long long id = bag_id(args, item);
                double total = 0;
                if (id != 0) {
                    const float *row = args.weight + (id - 1) * args.weight_row_stride;
                    const float *gradient = args.gradient + bag * args.grad_row_stride;
                    for (sm_index column = 0; column < args.width; ++column) {
                        total += (double)row[column * args.weight_column_stride] * gradient[column * args.grad_column_stride];
                    }
                }
                args.sample_gradient[item] = total;
            }
        }
    }
}

]=] .. bfloat16_helpers .. [=[
__device__ void copy_element_bits(void *output, sm_index to, const void *input, sm_index from, int bytes)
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
        else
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
    else if (target == sm_int32 && value >= -2147483648.0f && value < 2147483648.0f)
        ((int *)output)[to] = (int)value;
    else if (target == sm_int64 && value >= -9223372036854775808.0f && value < 9223372036854775808.0f)
        ((long long *)output)[to] = (long long)value;
    else atomicExch(invalid, 1);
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
                total += read_as_float(args.patches, offset + col * strides[2] + kx * strides[4], args.input_type);
            }
        }
        args.output[i] = total;
    }
}

extern "C" __global__ void sm_predicate_kernel(const __grid_constant__ sm_predicate args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = position(i, shape, shape + args.rank, args.rank);
        const float value = read_as_float(args.input, at, args.input_type);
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
            answer = read_as_float(args.input, at, args.input_type) != 0;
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

extern "C" __global__ void sm_scatter_kernel(const __grid_constant__ sm_axis_index args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(item, args.count) {
        sm_index to;
        if (!indexed_offset(args, shape, item, to)) continue;
        if (args.written) {
            const unsigned int bit = 1u << (to % 32);
            if (atomicOr(args.written + to / 32, bit) & bit) {
                atomicOr((unsigned int *)args.status, 2u);
                continue;
            }
        }
        const sm_index from = position(item, shape, shape + 3 * args.rank, args.rank);
        copy_element_bits(args.output, to, args.values, from, args.value_bytes);
    }
}

__device__ uint4 philox_block(sm_index position, unsigned int key_low, unsigned int key_high,
    unsigned int attempt = 0, unsigned int domain = 0)
{
    uint4 bits = make_uint4((unsigned int)position, (unsigned int)(position >> 32), attempt, domain);
    for (int round = 0; round < 10; ++round) {
        const unsigned int high0 = __umulhi(bits.x, 0xd2511f53u), low0 = bits.x * 0xd2511f53u;
        const unsigned int high1 = __umulhi(bits.z, 0xcd9e8d57u), low1 = bits.z * 0xcd9e8d57u;
        bits = make_uint4(high1 ^ bits.y ^ key_low, low1, high0 ^ bits.w ^ key_high, low0);
        key_low += 0x9e3779b9u;
        key_high += 0xbb67ae85u;
    }
    return bits;
}

__device__ float2 normal_pair(unsigned int first, unsigned int second)
{
    const float unit = 1.0f / 16777216.0f;
    const float radius = sqrtf(-2.0f * logf(((first >> 8) + 1) * unit));
    float sine, cosine;
    sincosf(6.2831853071795864769f * ((second >> 8) * unit), &sine, &cosine);
    return make_float2(radius * cosine, radius * sine);
}

template <bool Normal> __device__ void sample_random(const sm_random &args)
{
    const float unit = 1.0f / 16777216.0f;
    SM_GRID_LOOP(block, (args.count + 3) / 4) {
        const uint4 bits = philox_block(args.offset + block, args.key_low, args.key_high);
        float4 values;
        if (Normal) {
            const float2 a = normal_pair(bits.x, bits.y), b = normal_pair(bits.z, bits.w);
            values = make_float4(a.x, a.y, b.x, b.y);
        } else {
            values = make_float4((bits.x >> 8) * unit, (bits.y >> 8) * unit,
                (bits.z >> 8) * unit, (bits.w >> 8) * unit);
        }
        const sm_index item = block * 4;
        args.output[item] = values.x;
        if (item + 1 < args.count) args.output[item + 1] = values.y;
        if (item + 2 < args.count) args.output[item + 2] = values.z;
        if (item + 3 < args.count) args.output[item + 3] = values.w;
    }
}

extern "C" __global__ void sm_rand_kernel(const __grid_constant__ sm_random args)
{
    sample_random<false>(args);
}

extern "C" __global__ void sm_randn_kernel(const __grid_constant__ sm_random args)
{
    sample_random<true>(args);
}

__device__ sm_index random_word(sm_index position, unsigned int low, unsigned int high,
    unsigned int attempt, unsigned int domain)
{
    const uint4 bits = philox_block(position, low, high, attempt, domain);
    return ((sm_index)bits.y << 32) | bits.x;
}

__device__ double uniform53(const sm_random_distribution &args, sm_index index, unsigned int domain)
{
    return (random_word(args.offset + index, args.key_low, args.key_high, 0, domain) >> 11)
        * (1.0 / 9007199254740992.0);
}

__device__ bool bernoulli_coin(const sm_random_distribution &args, sm_index index, double p)
{
    unsigned int attempt = 0;
    while (p > 0) {
        const double scaled = p * 4294967296.0;
        const sm_index limit = (sm_index)scaled;
        const unsigned int word = (unsigned int)random_word(args.offset + index, args.key_low, args.key_high, attempt++, 3);
        if (word != limit) return word < limit;
        p = scaled - limit;
    }
    return false;
}

__device__ void write_random_index(void *output, sm_index index, sm_index value, int index64)
{
    if (index64) ((sm_index *)output)[index] = value;
    else ((unsigned int *)output)[index] = (unsigned int)value;
}

extern "C" __global__ void sm_randint_kernel(const __grid_constant__ sm_random_integer args)
{
    SM_GRID_LOOP(index, args.count) {
        const sm_index counter = args.offset + index;
        unsigned int attempt = 0;
        sm_index word;
        do {
            word = random_word(counter, args.key_low, args.key_high, attempt++, 2);
        } while (word < args.threshold);
        write_random_index(args.output, index, args.first + word % args.width, args.index64);
    }
}

extern "C" __global__ void sm_bernoulli_kernel(const __grid_constant__ sm_random_distribution args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(index, args.count) {
        const sm_index at = position(index, shape, shape + args.rank, args.rank);
        const float p = read_as_float(args.input, at, args.input_type);
        if (p >= 0 && p <= 1) ((unsigned char *)args.output)[index] = bernoulli_coin(args, index, p);
        else atomicExch(args.invalid, 1);
    }
}

extern "C" __global__ void sm_categorical_kernel(const __grid_constant__ sm_random_distribution args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(index, args.count) {
        const sm_index base = position(index / args.samples, shape, shape + args.rank, args.rank);
        double total = 0;
        sm_index last = 0;
        for (sm_index column = 0; column < args.width; ++column) {
            const float weight = read_as_float(args.input, base + column * args.stride, args.input_type);
            if (!(weight >= 0 && isfinite(weight))) { last = 0; break; }
            total += weight;
            if (weight > 0) last = column + 1;
        }
        if (last == 0) {
            atomicExch(args.invalid, 1);
            continue;
        }
        const double target = uniform53(args, index, 4) * total;
        double cumulative = 0;
        sm_index selected = last;
        for (sm_index column = 0; column < last; ++column) {
            cumulative += read_as_float(args.input, base + column * args.stride, args.input_type);
            if (cumulative > target) { selected = column + 1; break; }
        }
        write_random_index(args.output, index, selected, args.index64);
    }
}

extern "C" __global__ void sm_rope_tables_kernel(const __grid_constant__ sm_rope_tables args)
{
    const sm_index half = args.width / 2;
    SM_GRID_LOOP(i, args.count) {
        const sm_index row = i / half, pair = i % half;
        long long token = args.position_offset + (long long)row;
        if (args.positions) {
            const sm_index at = args.input_offset + row / args.time * args.batch_stride + row % args.time * args.time_stride;
            token = read_index(args.positions, at, args.index64);
        }
        // Match the CPU table generator by rounding only the finished coefficients.
        const double frequency = pow((double)args.base, -(double)pair / (double)half);
        double sine, cosine;
        sincos((double)token * frequency, &sine, &cosine);
        const sm_index output = row * args.width + pair;
        args.output[output] = (float)cosine;
        args.output[output + half] = (float)sine;
    }
}

extern "C" __global__ void sm_copy_kernel(const __grid_constant__ sm_copy args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = position(i, shape, shape + rank, rank);
        const sm_index source = args.scatter ? i : at;
        const sm_index destination = args.scatter ? at : i;
        copy_value(args.output, destination, args.input, source, args.source_type, args.target_type, nullptr);
    }
}

extern "C" __global__ void sm_add_gradient_slice(const __grid_constant__ sm_gradient_slice args)
{
    SM_GRID_LOOP(i, args.count) {
        sm_index outer = i, destination = 0, source = 0;
        for (int axis = (int)args.rank - 1; axis > 0; --axis) {
            const sm_index next = outer / args.shape[axis];
            const sm_index coordinate = outer - next * args.shape[axis];
            destination += coordinate * args.destination_strides[axis];
            source += coordinate * args.source_strides[axis];
            outer = next;
        }
        destination += outer * args.destination_strides[0];
        source += outer * args.source_strides[0];
        args.destination[destination] = (double)args.destination[destination] + args.source[source];
    }
}

]=] .. dropout_helper .. [=[
extern "C" __global__ void sm_dropout_kernel(const __grid_constant__ sm_dropout args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    SM_GRID_LOOP(i, args.count) {
        const sm_index offset = args.rank == 0 ? i : position(i, shape, shape + args.rank, args.rank);
        args.output[i] = dropout_keep(i, args.seed, args.threshold) ? args.input[offset] * args.scale : 0.0f;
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
                args.output[i] = words[lane] >= args.threshold ? args.input[offset] * args.scale : 0.0f;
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
        } else {
            args.output[i] = calculate(args.operation, x, read_tensor(args.b, a, b, c, d));
        }
    }
}

__device__ double combine_reduction(double value, double next, int maximum)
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
        const double value = args.input[offset];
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
        args.output[args.inplace ? offset : i] = (double)args.input[offset] * args.factor;
    }
}

__device__ double binary_cross_entropy_input(const sm_binary_cross_entropy &args, int slot, sm_index index)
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
        float *centered = args.centered + row * args.width;
        float *output = args.output + row * args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            values[col] = input[col * args.column_stride];
        }
        const float mean = ordered_row_sum(values, args.width, lane) / (float)args.width;
        for (sm_index col = lane; col < args.width; col += 32) {
            const float value = values[col] - mean;
            centered[col] = value;
            values[col] = value * value;
        }
        const float variance = ordered_row_sum(values, args.width, lane) / (float)args.width;
        const float deviation = sqrtf(variance + args.epsilon);
        if (lane == 0) args.deviation[row] = deviation;
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] = centered[col] / deviation;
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
            args.deviation[row] = deviation;
            if (args.mean) args.mean[row] = mean;
        }
        for (sm_index col = lane; col < args.width; col += 32) output[col] = values[col] / deviation;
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

extern "C" __global__ void sm_cross_entropy_targets_kernel(sm_cross_entropy_targets args)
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
        const float *scores = args.scores + row * args.classes;
        float maximum = -1.0f / 0.0f;
        for (sm_index col = 0; col < args.classes; ++col) {
            maximum = combine_reduction(maximum, scores[col], 1);
        }
        double other_sum = 0;
        for (sm_index col = 0; col < args.classes; ++col) {
            if (col == label - 1) continue;
            const float shifted = scores[col] - maximum;
            const float weight = exp((double)shifted);
            other_sum += weight;
        }
        finish_cross_entropy_row(args, row, maximum, scores[label - 1] - maximum, other_sum);
    }
}

extern "C" __global__ void sm_cross_entropy_backward(sm_cross_entropy args)
{
    SM_GRID_LOOP(i, args.rows * args.classes) {
        const sm_index row = i / args.classes;
        const sm_index col = i - row * args.classes;
        const float shifted = args.scores[i] - args.stats[2 * row];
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

        const float *scores = args.scores + row * args.classes;
        for (sm_index col = lane; col < args.classes; col += 32) values[col] = scores[col];
        const float maximum = ordered_row_max(values, args.classes, lane);
        for (sm_index col = lane; col < args.classes; col += 32) {
            const float shifted = values[col] - maximum;
            values[col] = col == label - 1 ? 0 : exp((double)shifted);
        }
        const float other_sum = ordered_row_sum(values, args.classes, lane);
        if (lane == 0) {
            finish_cross_entropy_row(args, row, maximum, scores[label - 1] - maximum, other_sum);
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
        const float *input = args.input + row * args.width;
        float *weights = args.weights + row * args.width;
        float *output = (float *)args.output + row * args.width;
        for (sm_index col = lane; col < args.width; col += 32) values[col] = input[col];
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
        for (sm_index col = lane; col < args.width; col += 32) output[col] = values[col] / denominator;
    }
}

extern "C" __global__ void sm_softmax_rows_backward(const __grid_constant__ sm_softmax_rows args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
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

        for (sm_index col = lane; col < args.width; col += 32) values[col] = input[col] == maximum;
        const float ties = ordered_row_sum(values, args.width, lane);
        for (sm_index col = lane; col < args.width; col += 32) {
            output[col] += (values[col] * maximum_grad) / ties;
        }
    }
}

template <typename T>
__device__ T softmax_warp_sum(T value)
{
    for (int bit = 16; bit > 0; bit >>= 1) value += __shfl_xor_sync(0xffffffff, value, bit);
    return value;
}

template <bool causal>
__device__ float softmax_score(const float *input, int column, int query, float divisor)
{
    if (!causal) return input[column];
    return column <= query ? input[column] / divisor : -1.0f / 0.0f;
}

template <bool causal, bool dropout = false, int items = 8>
__device__ void softmax_wide_forward(const sm_softmax_rows &args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
        float *weights = causal ? nullptr : args.weights + row * args.width;
        const int query = causal ? row % args.width : 0;
        float values[items];
        float maximum = -1.0f / 0.0f;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const int column = lane + 32 * item;
            values[item] = column < args.width ? softmax_score<causal>(input, column, query, args.divisor) : -1.0f / 0.0f;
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
        const float *input = args.input + row * args.width;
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
                const float score = softmax_score<causal>(input, column, query, args.divisor);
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
]=]

declarations = declarations .. order.declarations .. classification.declarations .. nonzero.declarations
local preamble = declarations .. "\nenum { " .. table.concat(names, ", ") .. " };\n" .. pointwise_helpers
return { declarations = declarations, codes = codes, pointwise_preamble = preamble,
    source = preamble .. kernels .. order.kernels .. classification.kernels .. nonzero.kernels,
    attention_preamble = "typedef unsigned long long sm_index;\n" .. bfloat16_helpers .. dropout_helper,
    max_fused_inputs = max_fused_inputs }
