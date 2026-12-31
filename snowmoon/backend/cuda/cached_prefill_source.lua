-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [=[
template<bool bounded>
__device__ void stage_kv(const sm_cached_prefill& args, int cache_head, int key_start, int staged,
                         unsigned int* key_pairs, unsigned int* value_pairs) {
    const unsigned short *key = args.k + cache_head * args.key_stride + (sm_index)key_start * head_width;
    const unsigned short *value = args.v + cache_head * args.value_stride + (sm_index)key_start * head_width;
    // Round up the last tile. The masked rows must read as zeros during matrix loads.
    const int staged_rows = bounded ? (staged + tile_rows - 1) / tile_rows * tile_rows : staged;
#if defined(SNOWMOON_PREFILL_ASYNC)
    constexpr int sectors_per_row = head_width / 8;
    for (int i = threadIdx.x; i < staged_rows * sectors_per_row; i += blockDim.x) {
        const int row = i / sectors_per_row;
        const int sector = i % sectors_per_row;
        const int address = 4 * (row * sectors_per_row + (sector ^ (row & 7)));
        const bool valid = !bounded || row < staged;
        const int src_bytes = valid ? 16 : 0;
        const auto copy = [&](unsigned int* dst, const unsigned short* src) {
            const auto shared = static_cast<unsigned int>(__cvta_generic_to_shared(dst + address));
            // A source size of zero fills the destination sector without a load.
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(shared), "l"(src + (valid ? i * 8 : 0)), "r"(src_bytes) : "memory");
        };
        copy(key_pairs, key);
        copy(value_pairs, value);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
#if defined(SNOWMOON_PREFILL_MATRIX_LOADS)
    // Copy whole swizzled sectors when the cache view preserves 16-byte alignment.
    if (((reinterpret_cast<unsigned long long>(key) | reinterpret_cast<unsigned long long>(value)) & 15u) == 0) {
        const auto* key_sectors = reinterpret_cast<const uint4*>(key);
        const auto* value_sectors = reinterpret_cast<const uint4*>(value);
        auto* staged_keys = reinterpret_cast<uint4*>(key_pairs);
        auto* staged_values = reinterpret_cast<uint4*>(value_pairs);
        constexpr int sectors_per_row = head_width / 8;
        for (int i = threadIdx.x; i < staged_rows * sectors_per_row; i += blockDim.x) {
            const int row = i / sectors_per_row;
            const int sector = i % sectors_per_row;
            const int address = row * sectors_per_row + (sector ^ (row & 7));
            staged_keys[address] = !bounded || row < staged ? key_sectors[i] : uint4{};
            staged_values[address] = !bounded || row < staged ? value_sectors[i] : uint4{};
        }
    } else
#endif
    {
        for (int i = threadIdx.x; i < staged_rows * head_width / 2; i += blockDim.x) {
            const int row = i / (head_width / 2);
            const int pair = i % (head_width / 2);
            const int address = row * (head_width / 2) + (pair ^ ((row & 7) * 4));
            key_pairs[address] = !bounded || row < staged ? reinterpret_cast<const unsigned int *>(key)[i] : 0;
            value_pairs[address] = !bounded || row < staged ? reinterpret_cast<const unsigned int *>(value)[i] : 0;
        }
    }
#endif
}

__device__ void wait_stage() {
#if defined(SNOWMOON_PREFILL_ASYNC)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

template<bool bounded, bool bf16_output = false>
__device__ void cached_prefill(const sm_cached_prefill& args) {
    constexpr int pairs_per_stage = key_step * head_width / 2;
#if defined(SNOWMOON_PREFILL_ASYNC)
    constexpr int stages = 2;
#else
    constexpr int stages = 1;
#endif
    __shared__ __align__(16) unsigned int key_storage[stages * pairs_per_stage];
    __shared__ __align__(16) unsigned int value_storage[stages * pairs_per_stage];
    const Warp warp;
    const int groups = args.heads / args.heads_per_group;
    const int queries_per_block = tile_rows * warps_per_block;
    const int blocks_per_head = (args.queries + queries_per_block - 1) / queries_per_block;
    const int batch = blockIdx.x / (blocks_per_head * args.heads);
    const int head = blockIdx.x / blocks_per_head % args.heads;
    const int cache_head = batch * groups + head / args.heads_per_group;
    const int block_query_start = blockIdx.x % blocks_per_head * queries_per_block;
    const int query_start = block_query_start + threadIdx.x / 32 * tile_rows;
    const sm_index output_base = (sm_index)(batch * args.heads + head) * args.queries * head_width;
    DotInput query;
    if (bounded && query_start + tile_rows > args.queries) {
        const auto* rows = args.q + output_base;
        const int row = query_start + warp.row;
        #pragma unroll
        for (int block = 0; block < head_width / 16; ++block) {
            const int column = block * 16 + warp.pair;
            const auto pair_at = [&](int r, int c) {
                if (r >= args.queries) return 0u;
                const auto* pair = rows + r * head_width + c;
                return pack_pair(pair[0], pair[1]);
            };
            query.block[block] = {{pair_at(row, column), pair_at(row + 8, column),
                                   pair_at(row, column + 8), pair_at(row + 8, column + 8)}};
        }
    } else {
        query = prepare_dot_input({args.q + output_base + query_start * head_width, head_width, 1}, warp);
    }
    const float minus_inf = -__int_as_float(0x7f800000);
    float maximum[2] = {minus_inf, minus_inf};
    float total[2] = {};
    Fragment result[head_width / 8] = {};
    const int key_limit = min(args.keys, args.offset + block_query_start + queries_per_block);

#if defined(SNOWMOON_PREFILL_ASYNC)
    int slot = 0;
    stage_kv<bounded>(args, cache_head, 0, min(key_step, args.keys), key_storage, value_storage);
    wait_stage();
#endif
    for (int key_start = 0; key_start < key_limit; key_start += key_step) {
        const int staged = min(key_step, args.keys - key_start);
#if defined(SNOWMOON_PREFILL_ASYNC)
        const auto* key_pairs = key_storage + slot;
        const auto* value_pairs = value_storage + slot;
        const int next_slot = pairs_per_stage - slot;
        const int next_start = key_start + key_step;
        if (next_start < key_limit) {
            stage_kv<bounded>(args, cache_head, next_start, min(key_step, args.keys - next_start),
                              key_storage + next_slot, value_storage + next_slot);
        }
#else
        const auto* key_pairs = key_storage;
        const auto* value_pairs = value_storage;
        stage_kv<bounded>(args, cache_head, key_start, staged, key_storage, value_storage);
        wait_stage();
#endif

        for (int tile_start = 0; tile_start < min(staged, key_limit - key_start); tile_start += tile_rows) {
            const Matrix key_transposed{reinterpret_cast<const unsigned short *>(key_pairs) + tile_start * head_width,
                                        1, head_width, 2};
            Fragment weights[2] = {dot_tile(query, key_transposed, 0, warp), dot_tile(query, key_transposed, 8, warp)};
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int query_end = args.offset + query_start + warp.row + row * 8;
                const int pair = row * 2;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int key_position = key_start + tile_start + half * 8 + warp.pair + i;
                        auto &score = weights[half].values[pair + i];
                        score = key_position <= query_end ? score * args.scale : minus_inf;
                    }
                }

                const float next_max = fmaxf(maximum[row], row_max(
                    fmaxf(weights[0].values[pair], weights[1].values[pair]),
                    fmaxf(weights[0].values[pair + 1], weights[1].values[pair + 1])));
                const float rescale = __expf(maximum[row] - next_max);
                maximum[row] = next_max;
                float sums[2] = {};
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        auto &weight = weights[half].values[pair + i];
                        weight = __expf(weight - next_max);
                        sums[i] += weight;
                    }
                }
                total[row] = total[row] * rescale + row_sum(sums[0], sums[1]);

                #pragma unroll
                for (int col = 0; col < head_width / 8; ++col) {
                    result[col].values[pair] *= rescale;
                    result[col].values[pair + 1] *= rescale;
                }
            }
            const Matrix values{reinterpret_cast<const unsigned short *>(value_pairs) + tile_start * head_width, head_width, 1, 1};
            accumulate(result, weights_left(weights), values, warp);
        }
        wait_stage();
#if defined(SNOWMOON_PREFILL_ASYNC)
        slot = next_slot;
#endif
    }

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const float inverse = 1.0f / total[row];
        #pragma unroll
        for (int col = 0; col < head_width / 8; ++col) {
            result[col].values[row * 2] *= inverse;
            result[col].values[row * 2 + 1] *= inverse;
        }
    }
    if (bf16_output) {
        // Each lane owns a pair of adjacent output features.
        const sm_index row_stride = args.heads * head_width / 2;
        auto* target = (unsigned int *)args.output + (sm_index)batch * args.queries * row_stride
            + head * (head_width / 2);
        #pragma unroll
        for (int tile = 0; tile < head_width / 8; ++tile) {
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int token = query_start + warp.row + 8 * row;
                const auto* values = result[tile].values + 2 * row;
                if (token < args.queries) {
                    target[token * row_stride + 4 * tile + warp.pair / 2] =
                        pack_pair(encode_bfloat16(values[0]), encode_bfloat16(values[1]));
                }
            }
        }
    } else {
        store((float *)args.output + output_base, args.queries, query_start, warp, result);
    }
}

#if !defined(SNOWMOON_PREFILL_BF16_OUTPUT)
extern "C" __global__ void sm_cached_prefill_forward(const __grid_constant__ sm_cached_prefill args) {
    cached_prefill<false>(args);
}

extern "C" __global__ void sm_cached_prefill_tail(const __grid_constant__ sm_cached_prefill args) {
    cached_prefill<true>(args);
}

#else
extern "C" __global__ void sm_cached_prefill_forward_bf16(const __grid_constant__ sm_cached_prefill args) {
    cached_prefill<false, true>(args);
}

extern "C" __global__ void sm_cached_prefill_tail_bf16(const __grid_constant__ sm_cached_prefill args) {
    cached_prefill<true, true>(args);
}
#endif
]=]
