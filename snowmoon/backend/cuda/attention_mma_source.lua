-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return function(width)
    return ("constexpr int head_width = %d;\n"):format(width) .. [=[
constexpr int tile_rows = 16;
constexpr int warps_per_block = 4;
constexpr unsigned int full_warp = 0xffffffffu;

struct Warp {
    int lane = threadIdx.x % 32;
    int row = lane / 4;
    int pair = (lane % 4) * 2;
};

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
    int row_stride, column_stride, swizzle;

    __device__ unsigned short at(int row, int column) const {
        if (swizzle == 1) return data[row * head_width + (column ^ ((row & 7) * 8))];
        if (swizzle == 2) return data[column * head_width + (row ^ ((column & 7) * 8))];
        return data[row * row_stride + column * column_stride];
    }
};

__device__ unsigned int pack_pair(unsigned short first, unsigned short second) {
    return unsigned(first) | (unsigned(second) << 16);
}

__device__ RightFragment load_right(Matrix right, int column, int inner, Warp warp) {
#if defined(SNOWMOON_PREFILL_MATRIX_LOADS)
    if (right.swizzle == 2) {
        const int row = column + (warp.lane & 7);
        const int k = inner + (warp.lane & 8);
        const auto address = static_cast<unsigned int>(
            __cvta_generic_to_shared(right.data + row * head_width + (k ^ ((row & 7) * 8))));
        RightFragment fragment;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(fragment.words[0]), "=r"(fragment.words[1]) : "r"(address));
        return fragment;
    }
    if (right.swizzle == 1) {
        const int row = inner + (warp.lane & 15);
        const auto address = static_cast<unsigned int>(
            __cvta_generic_to_shared(right.data + row * head_width + (column ^ ((row & 7) * 8))));
        RightFragment fragment;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(fragment.words[0]), "=r"(fragment.words[1]) : "r"(address));
        return fragment;
    }
#endif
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

]=]
end
