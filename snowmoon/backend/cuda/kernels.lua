local operations = { "identity", "add", "sub", "mul", "div", "pow", "maximum", "minimum",
    "neg", "exp", "log", "sqrt", "abs", "tanh", "eq", "lt", "le", "where" }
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
    float *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input a, b, c;
    int operation;
} sm_pointwise;
typedef struct {
    float *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input inputs[%d];
} sm_fused_pointwise;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_rank, reduction_count, offset;
    int maximum;
} sm_reduction;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index rows, rank, width, input_stride, output_stride, offset;
} sm_softmax;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, offset;
    int input_bfloat16, output_bfloat16;
} sm_cast;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, offset;
    int bfloat16;
} sm_scatter;
typedef struct {
    float *output;
    const void *left, *right;
    const sm_index *metadata;
    sm_index count, rank, rows, inner, columns;
    sm_index left_offset, left_row_stride, left_inner_stride;
    sm_index right_offset, right_inner_stride, right_column_stride;
    int bfloat16;
} sm_matmul;
typedef struct {
    float *output;
    const float *values, *indices;
    const sm_index *metadata;
    sm_index count, rank, width, classes, columns;
    sm_index index_offset, value_offset, row_stride, column_stride;
    int by_row;
    int *invalid;
    sm_index *heads, *links;
} sm_indexed;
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
    case op_sqrt: return sqrt(a);
    case op_abs: return fabs(a);
    case op_tanh: return tanh(a);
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

local kernels = [[
__device__ sm_index class_index(sm_indexed args, sm_index item)
{
    const sm_index offset = position(item, args.metadata, args.metadata + args.rank, args.rank);
    const float label = args.indices[args.index_offset + offset];
    return label >= 1 && (double)label <= (double)args.classes && floorf(label) == label ? (sm_index)label : 0;
}

extern "C" __global__ void sm_indexed_read_kernel(sm_indexed args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index item = i / args.width;
        const sm_index label = class_index(args, item);
        if (label == 0) {
            atomicExch(args.invalid, 1);
        } else {
            const sm_index row = args.by_row ? item : label - 1;
            const sm_index column = args.by_row ? label - 1 : i % args.width;
            args.output[i] = args.values[args.value_offset + row * args.row_stride + column * args.column_stride];
        }
    }
}

extern "C" __global__ void sm_indexed_add_kernel(sm_indexed args)
{
    const sm_index *gradient_strides = args.metadata + 2 * args.rank;
    SM_GRID_LOOP(item, args.count) {
        const sm_index label = class_index(args, item);
        if (label == 0) continue;
        const sm_index offset = args.value_offset + position(item, args.metadata, gradient_strides, args.rank);
        args.output[item * args.columns + label - 1] = args.values[offset];
    }
}

extern "C" __global__ void sm_embedding_group_kernel(sm_indexed args)
{
    SM_GRID_LOOP(item, args.count / args.width) {
        const sm_index label = class_index(args, item);
        if (label != 0) args.links[item] = atomicExch(args.heads + label - 1, item + 1);
    }
}

// Buckets contain one-based token positions. Merge their lists in place so
// each gradient sums in token order regardless of GPU scheduling.
extern "C" __global__ void sm_embedding_order_kernel(sm_indexed args)
{
    SM_GRID_LOOP(row, args.classes) {
        sm_index head = args.heads[row];
        if (head == 0 || args.links[head - 1] == 0) continue;
        for (sm_index width = 1; ; width *= 2) {
            sm_index input = head, sorted = 0, tail = 0, merges = 0;
            while (input != 0) {
                ++merges;
                sm_index left = input, right = input, left_count = 0, right_count = width;
                while (left_count < width && right != 0) {
                    ++left_count;
                    right = args.links[right - 1];
                }
                while (left_count > 0 || (right_count > 0 && right != 0)) {
                    sm_index next;
                    if (left_count > 0 && (right_count == 0 || right == 0 || left < right)) {
                        next = left;
                        left = args.links[left - 1];
                        --left_count;
                    } else {
                        next = right;
                        right = args.links[right - 1];
                        --right_count;
                    }
                    if (tail != 0) args.links[tail - 1] = next;
                    else sorted = next;
                    tail = next;
                }
                input = right;
            }
            args.links[tail - 1] = 0;
            head = sorted;
            if (merges == 1) break;
        }
        args.heads[row] = head;
    }
}

extern "C" __global__ void sm_embedding_gradient_kernel(sm_indexed args)
{
    const sm_index *gradient_strides = args.metadata + 2 * args.rank;
    SM_GRID_LOOP(i, args.classes * args.width) {
        const sm_index row = i / args.width;
        const sm_index channel = (i % args.width) * args.column_stride;
        float total = 0;
        for (sm_index item = args.heads[row]; item != 0; item = args.links[item - 1]) {
            const sm_index offset = position(item - 1, args.metadata, gradient_strides, args.rank);
            total += args.values[args.value_offset + offset + channel];
        }
        args.output[i] = total;
    }
}

extern "C" __global__ void sm_embedding_small_gradient_kernel(sm_indexed args)
{
    const sm_index *gradient_strides = args.metadata + 2 * args.rank;
    const sm_index tokens = args.count / args.width;
    SM_GRID_LOOP(i, args.classes * args.width) {
        const sm_index label = i / args.width + 1;
        const sm_index channel = (i % args.width) * args.column_stride;
        float total = 0;
        for (sm_index item = 0; item < tokens; ++item) {
            if (class_index(args, item) == label) {
                const sm_index offset = position(item, args.metadata, gradient_strides, args.rank);
                total += args.values[args.value_offset + offset + channel];
            }
        }
        args.output[i] = total;
    }
}

__device__ unsigned short encode_bfloat16(float value)
{
    const unsigned int bits = __float_as_uint(value);
    const unsigned int high = bits >> 16;
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return (unsigned short)(high | 0x40U);
    }
    return (unsigned short)((bits + 0x7fffU + (high & 1U)) >> 16);
}

__device__ float decode_bfloat16(unsigned short bits)
{
    return __uint_as_float((unsigned int)bits << 16);
}

extern "C" __global__ void sm_cast_kernel(sm_cast args)
{
    const sm_index *shape = args.metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index source = args.offset + position(i, shape, shape + rank, rank);
        if (args.input_bfloat16) {
            const unsigned short value = ((const unsigned short *)args.input)[source];
            if (args.output_bfloat16) {
                ((unsigned short *)args.output)[i] = value;
            } else {
                ((float *)args.output)[i] = decode_bfloat16(value);
            }
        } else {
            const float value = ((const float *)args.input)[source];
            if (args.output_bfloat16) {
                ((unsigned short *)args.output)[i] = encode_bfloat16(value);
            } else {
                ((float *)args.output)[i] = value;
            }
        }
    }
}

extern "C" __global__ void sm_pointwise_kernel(sm_pointwise args)
{
    const sm_index *shape = args.metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const double a = read(args.a, shape, shape + rank, rank, i);
        if (args.operation == op_where) {
            args.output[i] = a != 0 ? read(args.b, shape, shape + 2 * rank, rank, i)
                                    : read(args.c, shape, shape + 3 * rank, rank, i);
        } else {
            args.output[i] = calculate(args.operation, a, read(args.b, shape, shape + 2 * rank, rank, i));
        }
    }
}

extern "C" __global__ void sm_reduce_kernel(sm_reduction args)
{
    const sm_index *shape = args.metadata;
    const sm_index *reduce_shape = shape + 2 * args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index base = args.offset + position(i, shape, shape + args.rank, args.rank);
        double value = args.maximum ? -1.0 / 0.0 : 0.0;
        for (sm_index item = 0; item < args.reduction_count; ++item) {
            const sm_index at = position(item, reduce_shape, reduce_shape + args.reduction_rank, args.reduction_rank);
            const double next = args.input[base + at];
            value = args.maximum ? ((value != value || value >= next) ? value : next) : value + next;
        }
        args.output[i] = value;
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

extern "C" __global__ void sm_scatter_kernel(sm_scatter args)
{
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = args.offset + position(i, args.metadata, args.metadata + args.rank, args.rank);
        if (args.bfloat16) ((unsigned short *)args.output)[at] = ((const unsigned short *)args.input)[i];
        else ((float *)args.output)[at] = ((const float *)args.input)[i];
    }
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
        if (args.bfloat16) {
            const unsigned short *a = (const unsigned short *)args.left;
            const unsigned short *b = (const unsigned short *)args.right;
            float value = 0;
            for (sm_index k = 0; k < args.inner; ++k) {
                const float l = decode_bfloat16(a[left + k * args.left_inner_stride]);
                const float r = decode_bfloat16(b[right + k * args.right_inner_stride]);
                value += l * r;
            }
            args.output[i] = value;
        } else {
            const float *a = (const float *)args.left;
            const float *b = (const float *)args.right;
            double value = 0;
            for (sm_index k = 0; k < args.inner; ++k) {
                value += (double)a[left + k * args.left_inner_stride] * b[right + k * args.right_inner_stride];
            }
            args.output[i] = value;
        }
    }
}
]]

local preamble = declarations .. "\nenum { " .. table.concat(names, ", ") .. " };\n" .. pointwise_helpers
return { declarations = declarations, codes = codes, pointwise_preamble = preamble, source = preamble .. kernels,
    max_fused_inputs = max_fused_inputs }
