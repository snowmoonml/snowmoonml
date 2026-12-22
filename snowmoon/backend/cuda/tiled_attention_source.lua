-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [=[
// The CUDA backend supplies the argument declarations and shared kernel helpers.
constexpr int head_width = 64;
constexpr int tile_rows = 16;
constexpr int warps_per_block = 4;
constexpr unsigned int full_warp = 0xffffffffu;

struct Warp {
    int lane = threadIdx.x % 32;
    int row = lane / 4;
    int pair = (lane % 4) * 2;
};

struct AttentionTile {
    int group, start;
};

template<bool KeyValue>
__device__ AttentionTile attention_tile(const sm_tiled_args& args, int tile) {
    const int tiles_per_group = args.padded / tile_rows;
    if (tile >= args.groups * tiles_per_group) return {args.groups, 0};
    // Long query tiles visit more keys, while early key tiles visit more queries.
    // At medium contexts, keep the existing key schedule and order only the queries.
    constexpr int medium_tiles = 512 / tile_rows;
    constexpr int long_tiles = 1024 / tile_rows;
    if (tiles_per_group >= (KeyValue ? long_tiles : medium_tiles) && tiles_per_group <= long_tiles) {
        const int position = tile / args.groups;
        const int row = KeyValue ? position : tiles_per_group - 1 - position;
        return {tile % args.groups, row * tile_rows};
    }
    return {tile / tiles_per_group, tile % tiles_per_group * tile_rows};
}

struct Fragment {
    float values[4];
};

struct LeftFragment {
    unsigned int words[4];
};

struct RightFragment {
    unsigned int words[2];
};

struct Matrix {
    const unsigned short* data;
    int row_stride, column_stride;

    __device__ unsigned short at(int row, int column) const {
        return data[row * row_stride + column * column_stride];
    }
};

__device__ unsigned int pack_pair(unsigned short first, unsigned short second) {
    return unsigned(first) | (unsigned(second) << 16);
}

__device__ RightFragment load_right(Matrix right, int column, int inner, Warp warp) {
    const int c = column + warp.row;
    const int k = inner + warp.pair;
    return {{pack_pair(right.at(k, c), right.at(k + 1, c)),
             pack_pair(right.at(k + 8, c), right.at(k + 9, c))}};
}

__device__ Fragment multiply(LeftFragment left, RightFragment right, Fragment sum) {
    auto* s = sum.values;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                 : "r"(left.words[0]), "r"(left.words[1]), "r"(left.words[2]), "r"(left.words[3]),
                   "r"(right.words[0]), "r"(right.words[1]));
    return sum;
}

__device__ Fragment multiply(LeftFragment left, Matrix right, int column, int inner, Warp warp, Fragment sum) {
    return multiply(left, load_right(right, column, inner, warp), sum);
}

__device__ LeftFragment load_left(Matrix input, int inner, Warp warp) {
    const int row = warp.row;
    const int k = inner + warp.pair;
    return {{
        pack_pair(input.at(row, k), input.at(row, k + 1)),
        pack_pair(input.at(row + 8, k), input.at(row + 8, k + 1)),
        pack_pair(input.at(row, k + 8), input.at(row, k + 9)),
        pack_pair(input.at(row + 8, k + 8), input.at(row + 8, k + 9)),
    }};
}

__device__ Fragment dot_tile(Matrix left, Matrix right_transposed, int column, Warp warp) {
    Fragment result{};
    #pragma unroll
    for (int inner = 0; inner < head_width; inner += 16) {
        result = multiply(load_left(left, inner, warp), right_transposed, column, inner, warp, result);
    }
    return result;
}

struct DotInput {
    LeftFragment block[head_width / 16];
};

__device__ DotInput prepare_dot_input(Matrix input, Warp warp) {
    DotInput saved;
    #pragma unroll
    for (int block = 0; block < head_width / 16; ++block) {
        saved.block[block] = load_left(input, 16 * block, warp);
    }
    return saved;
}

__device__ Fragment dot_tile(const DotInput& left, Matrix right_transposed, int column, Warp warp) {
    Fragment result{};
    #pragma unroll
    for (int block = 0; block < head_width / 16; ++block) {
        result = multiply(left.block[block], right_transposed, column, 16 * block, warp, result);
    }
    return result;
}

struct DotRight {
    RightFragment block[2][head_width / 16];
};

__device__ DotRight prepare_dot_right(Matrix input, Warp warp) {
    DotRight saved;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int block = 0; block < head_width / 16; ++block) {
            saved.block[half][block] = load_right(input, 8 * half, 16 * block, warp);
        }
    }
    return saved;
}

__device__ Fragment dot_tile(Matrix left, const DotRight& right, int column, Warp warp) {
    Fragment result{};
    #pragma unroll
    for (int block = 0; block < head_width / 16; ++block) {
        result = multiply(load_left(left, 16 * block, warp), right.block[column / 8][block], result);
    }
    return result;
}

__device__ LeftFragment weights_left(const Fragment (&weights)[2]) {
    const auto* low = weights[0].values;
    const auto* high = weights[1].values;
    return {{
        pack_pair(encode_bfloat16(low[0]), encode_bfloat16(low[1])),
        pack_pair(encode_bfloat16(low[2]), encode_bfloat16(low[3])),
        pack_pair(encode_bfloat16(high[0]), encode_bfloat16(high[1])),
        pack_pair(encode_bfloat16(high[2]), encode_bfloat16(high[3])),
    }};
}

__device__ void accumulate(Fragment (&result)[head_width / 8], LeftFragment left, Matrix right, Warp warp) {
    #pragma unroll
    for (int tile = 0; tile < head_width / 8; ++tile) {
        result[tile] = multiply(left, right, tile * 8, 0, warp, result[tile]);
    }
}

__device__ void store(float* target, int time, int row, Warp warp, const Fragment (&result)[head_width / 8]) {
    #pragma unroll
    for (int tile = 0; tile < head_width / 8; ++tile) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = row + warp.row + 8 * (i / 2);
            if (q < time) target[q * head_width + tile * 8 + warp.pair + i % 2] = result[tile].values[i];
        }
    }
}

__device__ float read_view(const sm_tiled_view& view, int batch, int head, int row, int feature) {
    return view.data[batch * view.strides[0] + head * view.strides[1]
        + row * view.strides[2] + feature * view.strides[3]];
}

extern "C" __global__ void sm_tiled_pack(const __grid_constant__ sm_tiled_args args) {
    const int count = args.groups * args.padded * head_width;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += gridDim.x * blockDim.x) {
        const int group = index / (args.padded * head_width);
        const int row = index / head_width % args.padded;
        const int feature = index % head_width;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float value = row < args.time
                ? read_view(args.views[i], group / args.heads, group % args.heads, row, feature) : 0.0f;
            args.packed[i][index] = encode_bfloat16(value);
        }
    }
}

__device__ float dropout(const sm_tiled_args& args, int group, int query, int key) {
    const auto index = (sm_index(group) * args.time + query) * args.time + key;
    return dropout_keep(index, args.seed, args.threshold) ? args.dropout_scale : 0.0f;
}

__device__ float row_max(float a, float b) {
    const float value = fmaxf(a, b);
    const float pairs = fmaxf(value, __shfl_xor_sync(full_warp, value, 1));
    return fmaxf(pairs, __shfl_xor_sync(full_warp, pairs, 2));
}

__device__ float row_sum(float a, float b) {
    const float value = a + b;
    const float pairs = value + __shfl_xor_sync(full_warp, value, 1);
    return pairs + __shfl_xor_sync(full_warp, pairs, 2);
}

extern "C" __global__ void sm_tiled_forward(const __grid_constant__ sm_tiled_args args) {
    const Warp warp;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const auto location = attention_tile<false>(args, tile);
    const int group = location.group;
    if (group >= args.groups) return;
    const int query_start = location.start;
    const int offset = group * args.padded * head_width;
    const auto query = prepare_dot_input({args.packed[0] + offset + query_start * head_width, head_width, 1}, warp);
    const float minus_inf = -__int_as_float(0x7f800000);
    float maximum[2] = {minus_inf, minus_inf};
    float total[2]{};
    Fragment result[head_width / 8]{};

    // The two-pass variant mirrors eager's BF16 rounding after normalization.
    const int passes = args.normalize_weights ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        const bool statistics = pass == 0;
        const bool output_pass = pass + 1 == passes;
        for (int key_start = 0; key_start <= query_start; key_start += tile_rows) {
            const auto* key_data = args.packed[1] + offset + key_start * head_width;
            const Matrix key_transposed{key_data, 1, head_width};
            Fragment weights[2] = {dot_tile(query, key_transposed, 0, warp), dot_tile(query, key_transposed, 8, warp)};
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int q = query_start + warp.row + row * 8;
                const int pair = row * 2;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int k = key_start + half * 8 + warp.pair + i;
                        auto& score = weights[half].values[pair + i];
                        score = k <= q && k < args.time ? score * args.scale : minus_inf;
                    }
                }

                float rescale = 1.0f;
                if (statistics) {
                    const float next_max = fmaxf(maximum[row], row_max(
                        fmaxf(weights[0].values[pair], weights[1].values[pair]),
                        fmaxf(weights[0].values[pair + 1], weights[1].values[pair + 1])));
                    rescale = expf(maximum[row] - next_max);
                    maximum[row] = next_max;
                }
                const float normalization = statistics ? 1.0f : 1.0f / total[row];
                float sums[2]{};
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int k = key_start + half * 8 + warp.pair + i;
                        auto& weight = weights[half].values[pair + i];
                        const float numerator = expf(weight - maximum[row]);
                        sums[i] += numerator;
                        if (output_pass) weight = numerator * normalization * dropout(args, group, q, k);
                    }
                }
                if (statistics) total[row] = total[row] * rescale + row_sum(sums[0], sums[1]);
                if (output_pass && statistics) {
                    #pragma unroll
                    for (int col = 0; col < head_width / 8; ++col) {
                        result[col].values[pair] *= rescale;
                        result[col].values[pair + 1] *= rescale;
                    }
                }
            }
            if (output_pass) {
                const Matrix value{args.packed[2] + offset + key_start * head_width, head_width, 1};
                accumulate(result, weights_left(weights), value, warp);
            }
        }
    }

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const float normalizer = args.normalize_weights ? 1.0f : 1.0f / total[row];
        #pragma unroll
        for (int col = 0; col < head_width / 8; ++col) {
            result[col].values[row * 2] *= normalizer;
            result[col].values[row * 2 + 1] *= normalizer;
        }
        if (warp.pair == 0) {
            const int q = query_start + warp.row + row * 8;
            args.lse[group * args.padded + q] = maximum[row] + logf(total[row]);
        }
    }
    store(args.output + group * args.time * head_width, args.time, query_start, warp, result);
}

extern "C" __global__ void sm_tiled_pack_gradient(const __grid_constant__ sm_tiled_args args) {
    const int lane = threadIdx.x % 32;
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int group = index / args.padded;
    if (group >= args.groups) return;
    const int row = index % args.padded;
    float delta = 0.0f;
    #pragma unroll
    for (int feature = lane; feature < head_width; feature += 32) {
        const float grad = row < args.time
            ? read_view(args.views[0], group / args.heads, group % args.heads, row, feature) : 0.0f;
        const auto packed = encode_bfloat16(grad);
        args.packed_gradient[index * head_width + feature] = packed;
        if (!args.row_sum && row < args.time) {
            delta += decode_bfloat16(packed) * args.output[(group * args.time + row) * head_width + feature];
        }
    }
    if (!args.row_sum) {
        #pragma unroll
        for (int shift = 16; shift > 0; shift /= 2) delta += __shfl_down_sync(full_warp, delta, shift);
        if (lane == 0) args.delta[index] = delta;
    }
}

struct SoftmaxGradient {
    Fragment probability, upstream, dropped;
};

template<typename Input, typename Right>
__device__ SoftmaxGradient softmax_gradient_tile(const sm_tiled_args& args, int group, int q0, int k0,
    int column, const Input& query, const Right& kt, const Input& dy, const Right& vt, Warp warp) {
    const Fragment score = dot_tile(query, kt, column, warp);
    const Fragment dp = dot_tile(dy, vt, column, warp);
    SoftmaxGradient result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = q0 + warp.row + 8 * (i / 2);
        const int k = k0 + column + warp.pair + i % 2;
        const int index = group * args.padded + q;
        const float p = k <= q && q < args.time ? expf(score.values[i] * args.scale - args.lse[index]) : 0.0f;
        const float mask = dropout(args, group, q, k);
        result.probability.values[i] = p;
        result.upstream.values[i] = dp.values[i] * mask;
        result.dropped.values[i] = p * mask;
    }
    return result;
}

__device__ void accumulate_row_sum(const sm_tiled_args& args, int group, int q0, int k0,
    const DotInput& query, Matrix kt, const DotInput& dy, Matrix vt, Warp warp, Fragment& partial) {
    #pragma unroll
    for (int column = 0; column < tile_rows; column += 8) {
        const auto gradient = softmax_gradient_tile(args, group, q0, k0, column, query, kt, dy, vt, warp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) partial.values[i] += gradient.probability.values[i] * gradient.upstream.values[i];
    }
}

__device__ void store_row_sum(const sm_tiled_args& args, int group, int q0, Warp warp, Fragment partial) {
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const float sum = row_sum(partial.values[row * 2], partial.values[row * 2 + 1]);
        if (warp.pair == 0) args.delta[group * args.padded + q0 + warp.row + row * 8] = sum;
    }
}

extern "C" __global__ void sm_tiled_softmax_row_sum(const __grid_constant__ sm_tiled_args args) {
    const Warp warp;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const auto location = attention_tile<false>(args, tile);
    const int group = location.group;
    if (group >= args.groups) return;
    const int q0 = location.start;
    const int offset = group * args.padded * head_width;
    const auto query = prepare_dot_input({args.packed[0] + offset + q0 * head_width, head_width, 1}, warp);
    const auto dy = prepare_dot_input({args.packed_gradient + offset + q0 * head_width, head_width, 1}, warp);
    Fragment partial{};
    // Eager reduces p * dP before BF16 rounding of probabilities used by the value matmul.
    for (int k0 = 0; k0 <= q0; k0 += tile_rows) {
        const Matrix kt{args.packed[1] + offset + k0 * head_width, 1, head_width};
        const Matrix vt{args.packed[2] + offset + k0 * head_width, 1, head_width};
        accumulate_row_sum(args, group, q0, k0, query, kt, dy, vt, warp, partial);
    }
    store_row_sum(args, group, q0, warp, partial);
}

template<bool Keep>
struct QueryOperand {
    __device__ static Matrix prepare(Matrix input, Warp) { return input; }
    __device__ static const Matrix& select(const Matrix& current, const Matrix&) { return current; }
};

template<>
struct QueryOperand<true> {
    __device__ static DotInput prepare(Matrix input, Warp warp) { return prepare_dot_input(input, warp); }
    __device__ static const DotInput& select(const Matrix&, const DotInput& fixed) { return fixed; }
};

template<bool Keep>
struct KeyOperand {
    __device__ static Matrix prepare(Matrix input, Warp) { return input; }
    __device__ static const Matrix& select(const Matrix& current, const Matrix&) { return current; }
};

template<>
struct KeyOperand<true> {
    __device__ static DotRight prepare(Matrix input, Warp warp) { return prepare_dot_right(input, warp); }
    __device__ static const DotRight& select(const Matrix&, const DotRight& fixed) { return fixed; }
};

template<bool KeyValue>
__device__ void backward_tiles(const sm_tiled_args& args) {
    const Warp warp;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const auto location = attention_tile<KeyValue>(args, tile);
    const int group = location.group;
    if (group >= args.groups) return;
    const int start = location.start;
    const int offset = group * args.padded * head_width;
    const int begin = KeyValue ? start : 0;
    const int end = KeyValue ? args.padded : start + tile_rows;
    Fragment first[head_width / 8]{}, second[head_width / 8]{};
    // dQ advances the keys while dK and dV advance the queries. Load the fixed fragments once.
    using Left = QueryOperand<!KeyValue>;
    using Right = KeyOperand<KeyValue>;
    const auto fixed_query = Left::prepare({args.packed[0] + offset + start * head_width, head_width, 1}, warp);
    const auto fixed_dy = Left::prepare({args.packed_gradient + offset + start * head_width, head_width, 1}, warp);
    const auto fixed_key = Right::prepare({args.packed[1] + offset + start * head_width, 1, head_width}, warp);
    const auto fixed_value = Right::prepare({args.packed[2] + offset + start * head_width, 1, head_width}, warp);
    // Each warp owns its scratch rows. Read the gradient of the score tile transposed for dK and dV.
    constexpr int stride = 24;
    __shared__ unsigned short scratch[warps_per_block][2][tile_rows * stride];
    auto& shared = scratch[threadIdx.x / 32];

    for (int other = begin; other < end; other += tile_rows) {
        const int q0 = KeyValue ? other : start;
        const int k0 = KeyValue ? start : other;
        const Matrix query{args.packed[0] + offset + q0 * head_width, head_width, 1};
        const Matrix key{args.packed[1] + offset + k0 * head_width, head_width, 1};
        const Matrix value{args.packed[2] + offset + k0 * head_width, head_width, 1};
        const Matrix dy{args.packed_gradient + offset + q0 * head_width, head_width, 1};
        const Matrix kt{key.data, 1, head_width}, vt{value.data, 1, head_width};
        Fragment ds[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto gradient = softmax_gradient_tile(args, group, q0, k0, half * 8,
                Left::select(query, fixed_query), Right::select(kt, fixed_key),
                Left::select(dy, fixed_dy), Right::select(vt, fixed_value), warp);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = warp.row + 8 * (i / 2);
                const int col = half * 8 + warp.pair + i % 2;
                const int index = group * args.padded + q0 + row;
                const float dscore = gradient.probability.values[i] * (gradient.upstream.values[i] - args.delta[index]) * args.scale;
                ds[half].values[i] = dscore;
                if (KeyValue) {
                    shared[0][row * stride + col] = encode_bfloat16(dscore);
                    shared[1][row * stride + col] = encode_bfloat16(gradient.dropped.values[i]);
                }
            }
        }
        if (KeyValue) {
            __syncwarp();
            accumulate(first, load_left({shared[0], 1, stride}, 0, warp), query, warp);
            accumulate(second, load_left({shared[1], 1, stride}, 0, warp), dy, warp);
            __syncwarp();
        } else {
            accumulate(first, weights_left(ds), key, warp);
        }
    }
    const int destination = group * args.time * head_width;
    store(args.gradients[KeyValue ? 1 : 0] + destination, args.time, start, warp, first);
    if (KeyValue) store(args.gradients[2] + destination, args.time, start, warp, second);
}

extern "C" __global__ void sm_tiled_backward_query(const __grid_constant__ sm_tiled_args args) {
    backward_tiles<false>(args);
}

extern "C" __global__ void sm_tiled_backward_key_value(const __grid_constant__ sm_tiled_args args) {
    backward_tiles<true>(args);
}
]=]
