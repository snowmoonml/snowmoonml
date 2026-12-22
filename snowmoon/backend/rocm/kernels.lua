-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Shared verbatim by LuaJIT FFI and HIPRTC.
local declarations = [[
typedef unsigned long long sm_hip_index;
typedef struct { sm_hip_index rank, shape[16], strides[16]; } sm_hip_layout;
typedef struct { const void *data; float scalar; int boolean; sm_hip_layout layout; } sm_hip_operand;
typedef struct {
    sm_hip_index count;
    float *output;
    int operation;
    sm_hip_operand inputs[3];
} sm_hip_pointwise;
typedef struct {
    sm_hip_index count, bytes;
    const unsigned char *source;
    unsigned char *destination;
    sm_hip_layout input, output;
} sm_hip_copy;
typedef struct {
    sm_hip_index count, width;
    const float *source;
    void *destination;
    int operation, index_bytes;
    sm_hip_layout groups, reduce;
} sm_hip_reduce;
typedef struct {
    sm_hip_index count, rows, inner, columns, lhs_row, lhs_inner, rhs_inner, rhs_column;
    const float *lhs, *rhs;
    float *output;
    sm_hip_layout lhs_batches, rhs_batches;
} sm_hip_matmul;
typedef struct {
    sm_hip_index count, width, row_stride, column_stride, index_stride;
    const float *source;
    const void *labels;
    float *output;
    int index_bytes, backward;
} sm_hip_class;
]]

local operations = {
    "add", "sub", "mul", "div", "neg", "exp", "log", "sqrt", "tanh", "abs",
    "eq", "lt", "le", "where", "maximum", "minimum", "log1p", "expm1", "pow",
    "logaddexp", "weighted_log_probability", "sigmoid", "sigmoid_backward", "softplus", "erf",
}
local codes = {}
for index, name in ipairs(operations) do codes[name] = index - 1 end

local source = declarations .. [[
__device__ sm_hip_index thread_index() {
    return (sm_hip_index)blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ sm_hip_index offset(sm_hip_index position, const sm_hip_layout &layout) {
    sm_hip_index result = 0;
    for (sm_hip_index i = layout.rank; i > 0; --i) {
        sm_hip_index width = layout.shape[i - 1];
        result += (position % width) * layout.strides[i - 1];
        position /= width;
    }
    return result;
}

__device__ float read(const sm_hip_operand &arg, sm_hip_index position) {
    if (!arg.data) return arg.scalar;
    sm_hip_index i = offset(position, arg.layout);
    if (arg.boolean) return ((const unsigned char *)arg.data)[i] != 0;
    return ((const float *)arg.data)[i];
}

extern "C" __global__ void sm_hip_elementwise(sm_hip_pointwise p) {
    sm_hip_index i = thread_index();
    if (i >= p.count) return;
    float a = read(p.inputs[0], i), b = read(p.inputs[1], i), result = 0;
    float tail, z;
    switch (p.operation) {
        case op_add: result = a + b; break;
        case op_sub: result = a - b; break;
        case op_mul: result = a * b; break;
        case op_div: result = a / b; break;
        case op_neg: result = -a; break;
        case op_exp: result = expf(a); break;
        case op_log: result = logf(a); break;
        case op_sqrt: result = sqrtf(a); break;
        case op_tanh: result = tanhf(a); break;
        case op_abs: result = fabsf(a); break;
        case op_eq: result = a == b; break;
        case op_lt: result = a < b; break;
        case op_le: result = a <= b; break;
        case op_where: result = a != 0 ? b : read(p.inputs[2], i); break;
        case op_maximum: result = (__builtin_isnan(a) || a >= b) ? a : b; break;
        case op_minimum: result = (__builtin_isnan(a) || a <= b) ? a : b; break;
        case op_log1p: result = log1pf(a); break;
        case op_expm1: result = expm1f(a); break;
        case op_pow: result = powf(a, b); break;
        case op_logaddexp:
            if (__builtin_isnan(a) || __builtin_isnan(b)) result = a + b;
            else if (a == b && __builtin_isinf(a)) result = a;
            else result = fmaxf(a, b) + log1pf(expf(-fabsf(a - b)));
            break;
        case op_weighted_log_probability: result = a == 0 && b == -__builtin_inff() ? 0 : a * b; break;
        case op_sigmoid:
            tail = expf(-fabsf(a));
            result = (a >= 0 ? 1.0f : tail) / (1.0f + tail);
            break;
        case op_sigmoid_backward:
            tail = expf(-fabsf(b));
            z = 1.0f + tail;
            result = a * (tail / (z * z));
            break;
        case op_softplus: result = (a > 0 ? a : 0) + log1pf(expf(-fabsf(a))); break;
        case op_erf: result = erff(a); break;
    }
    p.output[i] = result;
}

extern "C" __global__ void sm_hip_copy_strided(sm_hip_copy p) {
    sm_hip_index i = thread_index();
    if (i >= p.count) return;
    sm_hip_index from = offset(i, p.input) * p.bytes, to = offset(i, p.output) * p.bytes;
    for (sm_hip_index j = 0; j < p.bytes; ++j) p.destination[to + j] = p.source[from + j];
}

__device__ bool better(float a, sm_hip_index i, float b, sm_hip_index j, bool minimum) {
    const sm_hip_index absent = (sm_hip_index)-1;
    if (i == absent) return false;
    if (j == absent) return true;
    if (__builtin_isnan(a)) return !__builtin_isnan(b) || i < j;
    if (__builtin_isnan(b)) return false;
    if (a == b) return i < j;
    return minimum ? a < b : a > b;
}

extern "C" __global__ void sm_hip_reduce_values(sm_hip_reduce p) {
    __shared__ float values[128];
    __shared__ sm_hip_index indices[128];
    unsigned row = blockIdx.x, lane = threadIdx.x;
    if (row >= p.count) return;
    sm_hip_index base = offset(row, p.groups), selected = (sm_hip_index)-1;
    float value = 0;
    bool extreme = p.operation >= 2, minimum = p.operation == 3;
    for (sm_hip_index i = lane; i < p.width; i += 128) {
        float input = p.source[base + offset(i, p.reduce)];
        if (!extreme) value += input;
        else if (better(input, i, value, selected, minimum)) {
            selected = i;
            value = input;
        }
    }
    values[lane] = value;
    indices[lane] = selected;
    __syncthreads();
    for (unsigned step = 64; step > 0; step /= 2) {
        if (lane < step) {
            if (!extreme) values[lane] += values[lane + step];
            else if (better(values[lane + step], indices[lane + step], values[lane], indices[lane], minimum)) {
                values[lane] = values[lane + step];
                indices[lane] = indices[lane + step];
            }
        }
        __syncthreads();
    }
    if (lane) return;
    if (p.index_bytes == 8) ((long long *)p.destination)[row] = indices[0] + 1;
    else if (p.index_bytes == 4) ((int *)p.destination)[row] = indices[0] + 1;
    else ((float *)p.destination)[row] = p.operation == 1 ? values[0] / (float)p.width : values[0];
}

extern "C" __global__ void sm_hip_matmul_strided(sm_hip_matmul p) {
    sm_hip_index i = thread_index();
    if (i >= p.count) return;
    sm_hip_index batch = i / (p.rows * p.columns);
    sm_hip_index row = (i / p.columns) % p.rows, col = i % p.columns;
    sm_hip_index a = offset(batch, p.lhs_batches) + row * p.lhs_row;
    sm_hip_index b = offset(batch, p.rhs_batches) + col * p.rhs_column;
    float sum = 0;
    for (sm_hip_index k = 0; k < p.inner; ++k) sum += p.lhs[a + k * p.lhs_inner] * p.rhs[b + k * p.rhs_inner];
    p.output[i] = sum;
}

extern "C" __global__ void sm_hip_select_class(sm_hip_class p) {
    sm_hip_index i = thread_index();
    if (i >= p.count) return;
    sm_hip_index row = p.backward ? i / p.width : i;
    sm_hip_index index = row * p.index_stride;
    long long label = p.index_bytes == 8 ? ((const long long *)p.labels)[index] : ((const int *)p.labels)[index];
    if (label < 1 || (sm_hip_index)label > p.width) {
        p.output[i] = __builtin_nanf("");
        return;
    }
    sm_hip_index column = (sm_hip_index)(label - 1);
    if (p.backward) p.output[i] = i % p.width == column ? p.source[row * p.row_stride] : 0.0f;
    else p.output[i] = p.source[row * p.row_stride + column * p.column_stride];
}
]]
local enums = {}
for index, name in ipairs(operations) do enums[index] = "op_" .. name end

return { source = "enum { " .. table.concat(enums, ", ") .. " };\n" .. source, declarations = declarations, codes = codes }
