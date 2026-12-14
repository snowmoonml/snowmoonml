local operations = { "identity", "add", "sub", "mul", "div", "pow", "maximum", "minimum",
    "neg", "exp", "log", "sqrt", "abs", "tanh", "eq", "lt", "le", "where", "erf" }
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
    sm_index inline_metadata[32];
} sm_pointwise;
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
    float *output;
    const float *input, *gradient;
    sm_index count;
} sm_gelu;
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
    float *output;
    const float *input;
    sm_index count, reduction_count, output_stride, reduction_stride;
    int maximum;
} sm_contiguous_reduction;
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
    const float *scores, *labels, *upstream;
    sm_index rows, classes, upstream_stride;
    int *invalid;
} sm_cross_entropy;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index rows, rank, width, input_stride, output_stride, offset;
} sm_softmax;
typedef struct {
    float *output, *weights, *stats;
    const float *input, *gradient;
    sm_index rows, width, rank;
    sm_index shape[4], strides[4];
    float divisor;
    unsigned int dropout_seed, dropout_threshold;
    float dropout_scale;
} sm_softmax_rows;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int input_bfloat16, output_bfloat16, scatter;
    sm_index inline_metadata[16];
} sm_copy;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index count, rank;
    unsigned int threshold, seed;
    float scale;
    sm_index inline_metadata[16];
} sm_dropout;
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
    sm_index inline_metadata[25];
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
    case op_erf: return erf(a);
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

__device__ sm_index checked_class(float label, sm_index classes)
{
    return label >= 1 && (double)label <= (double)classes && floorf(label) == label ? (sm_index)label : 0;
}

__device__ const sm_index *indexed_shape(const sm_indexed &args)
{
    return args.metadata ? args.metadata : args.inline_metadata;
}

__device__ sm_index class_index(const sm_indexed &args, const sm_index *shape, sm_index item)
{
    const sm_index offset = position(item, shape, shape + args.rank, args.rank);
    return checked_class(args.indices[args.index_offset + offset], args.classes);
}

extern "C" __global__ void sm_indexed_read_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    SM_GRID_LOOP(i, args.count) {
        const sm_index item = i / args.width;
        const sm_index label = class_index(args, shape, item);
        if (label == 0) {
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

extern "C" __global__ void sm_embedding_gradient_kernel(const __grid_constant__ sm_indexed args)
{
    const sm_index *shape = indexed_shape(args);
    const sm_index *gradient_strides = shape + 2 * args.rank;
    SM_GRID_LOOP(i, args.classes * args.width) {
        const sm_index row = i / args.width;
        const sm_index channel = (i % args.width) * args.column_stride;
        float total = 0;
        for (sm_index item = args.heads[row]; item != 0; item = args.links[item - 1]) {
            const sm_index offset = position(item - 1, shape, gradient_strides, args.rank);
            total += args.values[args.value_offset + offset + channel];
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
            offsets[item] = selected ? position(item, shape, gradient_strides, args.rank) + 1 : 0;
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
            const sm_index base = args.value_offset + column * args.column_stride;
            float total = 0;
            for (unsigned int item = 0; item < matches; ++item) {
                total += args.values[base + offsets[item]];
            }
            args.output[row * args.width + column] = total;
        }
        __syncthreads();
    }
}

]=] .. bfloat16_helpers .. [=[
extern "C" __global__ void sm_copy_kernel(const __grid_constant__ sm_copy args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index rank = args.rank;
    SM_GRID_LOOP(i, args.count) {
        const sm_index at = position(i, shape, shape + rank, rank);
        const sm_index source = args.scatter ? i : at;
        const sm_index destination = args.scatter ? at : i;
        if (args.input_bfloat16) {
            const unsigned short value = ((const unsigned short *)args.input)[source];
            if (args.output_bfloat16) {
                ((unsigned short *)args.output)[destination] = value;
            } else {
                ((float *)args.output)[destination] = decode_bfloat16(value);
            }
        } else {
            const float value = ((const float *)args.input)[source];
            if (args.output_bfloat16) {
                ((unsigned short *)args.output)[destination] = encode_bfloat16(value);
            } else {
                ((float *)args.output)[destination] = value;
            }
        }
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

extern "C" __global__ void sm_pointwise_kernel(const __grid_constant__ sm_pointwise args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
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

extern "C" __global__ void sm_gelu_forward(sm_gelu args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = args.input[i];
        const float z = x / 1.41421356237f;
        args.output[i] = x * (0.5f + 0.5f * erff(z));
    }
}

extern "C" __global__ void sm_gelu_backward(sm_gelu args)
{
    SM_GRID_LOOP(i, args.count) {
        const float x = args.input[i], g = args.gradient[i];
        const float z = x / 1.41421356237f;
        const float direct = g * (0.5f + 0.5f * erff(z));
        const float through_erf = ((g * x) * 0.5f) * 1.12837916710f;
        args.output[i] = direct + (through_erf * expf(-(z * z))) / 1.41421356237f;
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

extern "C" __global__ void sm_cross_entropy_forward(sm_cross_entropy args)
{
    SM_GRID_LOOP(row, args.rows) {
        const sm_index label = checked_class(args.labels[row], args.classes);
        if (label == 0) {
            invalid_cross_entropy_row(args, row);
            continue;
        }
        const float *scores = args.scores + row * args.classes;
        float maximum = -1.0f / 0.0f;
        for (sm_index col = 0; col < args.classes; ++col) {
            maximum = combine_reduction(maximum, scores[col], 1);
        }
        double sum = 0;
        for (sm_index col = 0; col < args.classes; ++col) {
            const float shifted = scores[col] - maximum;
            const float weight = exp((double)shifted);
            sum += weight;
        }
        const float denominator = sum;
        const float log_norm = log((double)denominator);
        const float selected = scores[label - 1] - maximum;
        args.stats[2 * row] = maximum;
        args.stats[2 * row + 1] = denominator;
        args.output[row] = log_norm - selected;
    }
}

extern "C" __global__ void sm_cross_entropy_backward(sm_cross_entropy args)
{
    SM_GRID_LOOP(i, args.rows * args.classes) {
        const sm_index row = i / args.classes;
        const sm_index col = i - row * args.classes;
        const float shifted = args.scores[i] - args.stats[2 * row];
        const float weight = exp((double)shifted);
        const float probability = weight / args.stats[2 * row + 1];
        const float selected = col + 1 == (sm_index)args.labels[row] ? 1.0f : 0.0f;
        args.output[i] = args.upstream[row * args.upstream_stride] * (probability - selected);
    }
}

extern "C" __global__ void sm_cross_entropy_rows(sm_cross_entropy args)
{
    __shared__ float scratch[4][128];
    const int lane = threadIdx.x % 32;
    float *values = scratch[threadIdx.x / 32];
    SM_WARP_ROWS(row, args.rows) {
        const unsigned int label = __shfl_sync(0xffffffff,
            lane == 0 ? (unsigned int)checked_class(args.labels[row], args.classes) : 0, 0);
        if (label == 0) {
            if (lane == 0) invalid_cross_entropy_row(args, row);
            continue;
        }

        const float *scores = args.scores + row * args.classes;
        for (sm_index col = lane; col < args.classes; col += 32) values[col] = scores[col];
        const float maximum = ordered_row_max(values, args.classes, lane);
        for (sm_index col = lane; col < args.classes; col += 32) {
            const float shifted = values[col] - maximum;
            values[col] = exp((double)shifted);
        }
        const float denominator = ordered_row_sum(values, args.classes, lane);
        if (lane == 0) {
            const float log_norm = log((double)denominator);
            const float selected = scores[label - 1] - maximum;
            args.stats[2 * row] = maximum;
            args.stats[2 * row + 1] = denominator;
            args.output[row] = log_norm - selected;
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
        float *output = args.output + row * args.width;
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
        float *output = args.output + row * args.width;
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

template <bool causal, bool dropout = false>
__device__ void softmax_wide_forward(const sm_softmax_rows &args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
        float *weights = causal ? nullptr : args.weights + row * args.width;
        float *output = args.output + row * args.width;
        const int query = causal ? row % args.width : 0;
        float values[8];
        float maximum = -1.0f / 0.0f;
        #pragma unroll
        for (int item = 0; item < 8; ++item) {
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
        for (int item = 0; item < 8; ++item) {
            const int column = lane + 32 * item;
            values[item] = column < args.width ? expf(values[item] - maximum) : 0;
            total += values[item];
        }
        const float denominator = (float)softmax_warp_sum(total);
        if (lane == 0) {
            args.stats[2 * row] = maximum;
            args.stats[2 * row + 1] = 1.0f / denominator;
        }
        const float inverse = 1.0f / denominator;
        #pragma unroll
        for (int item = 0; item < 8; ++item) {
            const int column = lane + 32 * item;
            if (column < args.width) {
                if (!causal) weights[column] = values[item];
                const float probability = values[item] * inverse;
                const sm_index index = row * args.width + column;
                output[column] = dropout
                    ? (dropout_keep(index, args.dropout_seed, args.dropout_threshold) ? probability * args.dropout_scale : 0.0f)
                    : probability;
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

template <bool causal, bool dropout = false>
__device__ void softmax_wide_backward(const sm_softmax_rows &args)
{
    const int lane = threadIdx.x % 32;
    SM_WARP_ROWS(row, args.rows) {
        const float *input = args.input + row * args.width;
        const float *weights = causal ? nullptr : args.weights + row * args.width;
        float *output = args.output + row * args.width;
        const int query = causal ? row % args.width : 0;
        const sm_index offset = position(row, args.shape, args.strides, args.rank - 1);
        const sm_index stride = args.strides[args.rank - 1];
        const float maximum = args.stats[2 * row];
        const float inverse = args.stats[2 * row + 1];
        float direct[8], weight[8];
        unsigned int max_mask = 0;
        double denominator_grad = 0;
        #pragma unroll
        for (int item = 0; item < 8; ++item) {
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
        for (int item = 0; item < 8; ++item) {
            if (lane + 32 * item < args.width) {
                direct[item] = (direct[item] + correction) * weight[item];
                maximum_grad -= direct[item];
            }
        }
        const float max_grad = (float)softmax_warp_sum(maximum_grad);
        const float ties = softmax_warp_sum(__popc(max_mask));
        const float tie_grad = max_grad / ties;
        #pragma unroll
        for (int item = 0; item < 8; ++item) {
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
]=]

local preamble = declarations .. "\nenum { " .. table.concat(names, ", ") .. " };\n" .. pointwise_helpers
return { declarations = declarations, codes = codes, pointwise_preamble = preamble, source = preamble .. kernels,
    attention_preamble = "typedef unsigned long long sm_index;\n" .. bfloat16_helpers .. dropout_helper,
    max_fused_inputs = max_fused_inputs }
