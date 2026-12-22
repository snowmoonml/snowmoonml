-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [=[
#include <metal_stdlib>
using namespace metal;

struct TensorLayout {
    uint rank;
    uint shape[16];
    uint strides[16];
};

inline uint logical_offset(uint linear, constant TensorLayout &layout) {
    uint offset = 0;
    for (uint i = layout.rank; i > 0; --i) {
        uint width = layout.shape[i - 1];
        offset += (linear % width) * layout.strides[i - 1];
        linear /= width;
    }
    return offset;
}

struct CopyParameters {
    uint input_offset, output_offset, item_bytes;
    TensorLayout input, output;
};

kernel void copy_strided(device const uchar *input [[buffer(0)]],
                         device uchar *output [[buffer(1)]],
                         constant CopyParameters &p [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint from = p.input_offset + logical_offset(i, p.input);
    uint to = p.output_offset + logical_offset(i, p.output);
    if (p.item_bytes == 4) {
        reinterpret_cast<device uint *>(output)[to] = reinterpret_cast<device const uint *>(input)[from];
    } else {
        for (uint byte = 0; byte < p.item_bytes; ++byte)
            output[to * p.item_bytes + byte] = input[from * p.item_bytes + byte];
    }
}

struct PointwiseParameters {
    uint operation, scalar_mask, boolean_mask;
    uint bindings[3];
    uint offsets[3];
    float scalars[3];
    TensorLayout inputs[3];
};

inline float element(device const uchar *a, device const uchar *b, device const uchar *c,
                     constant PointwiseParameters &p, uint argument, uint i) {
    if (p.scalar_mask & (1u << argument)) return p.scalars[argument];
    uint binding = p.bindings[argument];
    device const uchar *buffer = binding == 0 ? a : (binding == 1 ? b : c);
    uint offset = p.offsets[argument] + logical_offset(i, p.inputs[argument]);
    if (p.boolean_mask & (1u << argument)) return buffer[offset] != 0;
    return reinterpret_cast<device const float *>(buffer)[offset];
}

inline float sigmoid(float x) {
    float tail = exp(-abs(x));
    return x >= 0.0f ? 1.0f / (1.0f + tail) : tail / (1.0f + tail);
}

inline float log_one_plus(float x) {
    float rounded = 1.0f + x;
    if (rounded == 1.0f) return x;
    if (rounded <= 0.0f || !isfinite(rounded)) return log(rounded);
    return log(rounded) + (x - (rounded - 1.0f)) / rounded;
}

inline float exp_minus_one(float x) {
    if (abs(x) >= 0.25f) return exp(x) - 1.0f;
    float tail = 0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f
        + x * (1.0f / 720.0f + x / 5040.0f))));
    return fma(x * x, tail, x);
}

inline float apply_pointwise(device const uchar *a, device const uchar *b, device const uchar *c,
                             constant PointwiseParameters &p, uint i) {
    float x = element(a, b, c, p, 0, i);
    float y = element(a, b, c, p, 1, i);
    float result = 0;
    switch (p.operation) {
        case 0: result = x + y; break;
        case 1: result = x - y; break;
        case 2: result = x * y; break;
        case 3: result = x / y; break;
        case 4: result = -x; break;
        case 5: result = exp(x); break;
        case 6: result = log(x); break;
        case 7: result = sqrt(x); break;
        case 8: result = tanh(x); break;
        case 9: result = abs(x); break;
        case 10: result = x == y; break;
        case 11: result = x < y; break;
        case 12: result = x <= y; break;
        case 13: result = x != 0.0f ? y : element(a, b, c, p, 2, i); break;
        case 14: result = (isnan(x) || x >= y) ? x : y; break;
        case 15: result = (isnan(x) || x <= y) ? x : y; break;
        case 16: result = sigmoid(x); break;
        case 17: { float tail = exp(-abs(y)); float z = 1 + tail; result = x * tail / (z * z); break; }
        case 18: result = max(x, 0.0f) + log_one_plus(exp(-abs(x))); break;
        case 19: result = log_one_plus(x); break;
        case 20: result = exp_minus_one(x); break;
        case 21: {
            if (x < 0 && isfinite(y) && trunc(y) == y) {
                float magnitude = pow(-x, y);
                result = fmod(abs(y), 2.0f) == 1.0f ? -magnitude : magnitude;
            } else { result = pow(x, y); }
            break;
        }
        case 22: {
            if (isnan(x) || isnan(y)) result = x + y;
            else if (x == y && isinf(x)) result = x;
            else result = max(x, y) + log_one_plus(exp(-abs(x - y)));
            break;
        }
        case 23: result = x == 0 && y == -INFINITY ? 0 : x * y; break;
        case 24: {
            float t = 1.0f / (1.0f + 0.3275911f * abs(x));
            float polynomial = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f)
                  * t - 0.284496736f) * t + 0.254829592f) * t;
            result = x == 0.0f ? x : copysign(1.0f - polynomial * exp(-x * x), x);
            break;
        }
    }
    return result;
}

kernel void pointwise_1(device const uchar *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant PointwiseParameters &p [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    output[i] = apply_pointwise(input, input, input, p, i);
}

kernel void pointwise_2(device const uchar *a [[buffer(0)]],
                        device const uchar *b [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        constant PointwiseParameters &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    output[i] = apply_pointwise(a, b, b, p, i);
}

kernel void pointwise_3(device const uchar *a [[buffer(0)]],
                        device const uchar *b [[buffer(1)]],
                        device const uchar *c [[buffer(2)]],
                        device float *output [[buffer(3)]],
                        constant PointwiseParameters &p [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    output[i] = apply_pointwise(a, b, c, p, i);
}

kernel void fill_fp32(device float *output [[buffer(0)]],
                      constant float &value [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    output[i] = value;
}

struct ReductionParameters {
    uint operation, input_offset, width, index_words;
    TensorLayout groups, reduction;
};

inline bool better(float x, uint xi, float y, uint yi, bool minimum) {
    if (xi == 0xffffffffu) return false;
    if (yi == 0xffffffffu) return true;
    if (isnan(x)) return !isnan(y) || xi < yi;
    if (isnan(y)) return false;
    if (x == y) return xi < yi;
    return minimum ? x < y : x > y;
}

kernel void reduce_values(device const float *input [[buffer(0)]],
                          device uint *output [[buffer(1)]],
                          constant ReductionParameters &p [[buffer(2)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float values[64];
    threadgroup uint indices[64];
    uint base = p.input_offset + logical_offset(group, p.groups);
    float value = 0;
    uint index = 0xffffffffu;
    bool extreme = p.operation >= 2;
    for (uint j = lane; j < p.width; j += 64) {
        float x = input[base + logical_offset(j, p.reduction)];
        if (!extreme) value += x;
        else if (better(x, j, value, index, p.operation == 3)) {
            value = x;
            index = j;
        }
    }
    values[lane] = value;
    indices[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 32; step > 0; step /= 2) {
        if (lane < step) {
            if (!extreme) values[lane] += values[lane + step];
            else if (better(values[lane + step], indices[lane + step], values[lane], indices[lane], p.operation == 3)) {
                values[lane] = values[lane + step];
                indices[lane] = indices[lane + step];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane != 0) return;
    if (p.index_words) {
        output[group * p.index_words] = indices[0] + 1;
        if (p.index_words == 2) output[group * 2 + 1] = 0;
    } else {
        float result = values[0];
        if (p.operation == 1) result /= float(p.width);
        output[group] = as_type<uint>(result);
    }
}

struct MatmulParameters {
    uint rows, columns, inner;
    uint a_offset, b_offset, a_rows, a_inner, b_inner, b_columns;
    TensorLayout a_batches, b_batches;
};

inline float dot_element(device const float *a, device const float *b, constant MatmulParameters &p, uint i) {
    uint column = i % p.columns;
    uint row = (i / p.columns) % p.rows;
    uint batch = (i / p.columns) / p.rows;
    uint x = p.a_offset + logical_offset(batch, p.a_batches) + row * p.a_rows;
    uint y = p.b_offset + logical_offset(batch, p.b_batches) + column * p.b_columns;
    float value = 0;
    for (uint k = 0; k < p.inner; ++k)
        value = fma(a[x + k * p.a_inner], b[y + k * p.b_inner], value);
    return value;
}

kernel void matmul_strided(device const float *a [[buffer(0)]],
                           device const float *b [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant MatmulParameters &p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    output[i] = dot_element(a, b, p, i);
}

kernel void matmul_shared(device const float *input [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant MatmulParameters &p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    output[i] = dot_element(input, input, p, i);
}

struct ClassParameters {
    uint width, source_offset, label_offset, label_stride, words, row_stride, column_stride;
};

kernel void select_class(device const float *scores [[buffer(0)]],
                         device const uint *labels [[buffer(1)]],
                         device float *result [[buffer(2)]],
                         constant ClassParameters &p [[buffer(3)]],
                         uint row [[thread_position_in_grid]]) {
    uint label = labels[(p.label_offset + row * p.label_stride) * p.words] - 1;
    result[row] = scores[p.source_offset + p.row_stride * row + label * p.column_stride];
}

kernel void select_class_backward(device const float *gradient [[buffer(0)]],
                                  device const uint *labels [[buffer(1)]],
                                  device float *result [[buffer(2)]],
                                  constant ClassParameters &p [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    uint row = i / p.width;
    uint label = labels[(p.label_offset + row * p.label_stride) * p.words] - 1;
    result[i] = i % p.width == label ? gradient[p.source_offset + p.row_stride * row] : 0.0f;
}
]=]
