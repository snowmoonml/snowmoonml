-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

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
    case op_sin: return sin(a);
    case op_cos: return cos(a);
    case op_tan: return tan(a);
    case op_asin: return asin(a);
    case op_acos: return acos(a);
    case op_atan: return atan(a);
    case op_sinh: return sinh(a);
    case op_cosh: return cosh(a);
    case op_asinh: return asinh(a);
    case op_acosh: return acosh(a);
    case op_erfc: return erfc(a);
    case op_cbrt: return cbrt(a);
    case op_exp2: return exp2(a);
    case op_sinc: return a == 0.0 ? 1.0 : sin(3.14159265358979323846 * a) / (3.14159265358979323846 * a);
    case op_atan2: return atan2(a, b);
    case op_atanh: return atanh(a);
    case op_fmax: return fmax(a, b);
    case op_fmin: return fmin(a, b);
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

local softmax_input_helper = [=[
__device__ float softmax_row_input(const sm_softmax_rows &args, sm_index row, int column)
{
    const sm_index index = row * args.width + column;
    return args.input_bfloat16
        ? decode_bfloat16(((const unsigned short *)args.input)[index])
        : ((const float *)args.input)[index];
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

return {
    pointwise_helpers = pointwise_helpers,
    bfloat16_helpers = bfloat16_helpers,
    softmax_input_helper = softmax_input_helper,
    dropout_helper = dropout_helper,
}
