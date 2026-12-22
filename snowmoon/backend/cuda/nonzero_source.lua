-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local declarations = [[
typedef struct {
    const void *input;
    const sm_index *metadata, *offsets;
    sm_index *counts, *output;
    sm_index count, tiles, rank, capacity;
    int input_type, contiguous;
    sm_index inline_metadata[32];
} sm_nonzero;

typedef struct {
    sm_index *values;
    sm_index *sums;
    sm_index count, tiles;
} sm_nonzero_scan;

typedef struct {
    sm_index *output;
    const sm_index *total;
    sm_index capacity, rank;
} sm_nonzero_padding;
]]

local kernels = [[
// Each 128-thread tile preserves logical input order independently.
__device__ sm_index nonzero_prefix(sm_index value, sm_index *warp_totals)
{
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    sm_index sum = value;
    for (unsigned step = 1; step < 32; step *= 2) {
        const sm_index previous = __shfl_up_sync(0xffffffff, sum, step);
        if (lane >= step) sum += previous;
    }
    if (lane == 31) warp_totals[warp] = sum;
    __syncthreads();
    for (unsigned i = 0; i < warp; ++i) sum += warp_totals[i];
    return sum;
}

__device__ bool nonzero_selected(const sm_nonzero &args, sm_index index)
{
    if (index >= args.count) return false;
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const sm_index offset = args.contiguous ? index : position(index, shape, shape + args.rank, args.rank);
    return read_as_float(args.input, offset, args.input_type) != 0;
}

extern "C" __global__ void sm_nonzero_count(const __grid_constant__ sm_nonzero args)
{
    __shared__ sm_index warp_totals[4];
    for (sm_index tile = blockIdx.x; tile < args.tiles; tile += gridDim.x) {
        const sm_index index = tile * blockDim.x + threadIdx.x;
        const sm_index sum = nonzero_prefix(nonzero_selected(args, index), warp_totals);
        if (threadIdx.x + 1 == blockDim.x) args.counts[tile] = sum;
        __syncthreads();
    }
}

extern "C" __global__ void sm_nonzero_scan_tiles(sm_nonzero_scan args)
{
    __shared__ sm_index warp_totals[4];
    for (sm_index tile = blockIdx.x; tile < args.tiles; tile += gridDim.x) {
        const sm_index index = tile * blockDim.x + threadIdx.x;
        const sm_index value = index < args.count ? args.values[index] : 0;
        const sm_index sum = nonzero_prefix(value, warp_totals);
        if (index < args.count) args.values[index] = sum - value;
        if (threadIdx.x + 1 == blockDim.x) args.sums[tile] = sum;
        __syncthreads();
    }
}

extern "C" __global__ void sm_nonzero_add_tile_offsets(sm_nonzero_scan args)
{
    SM_GRID_LOOP(index, args.count) {
        args.values[index] += args.sums[index / blockDim.x];
    }
}

extern "C" __global__ void sm_nonzero_write(const __grid_constant__ sm_nonzero args)
{
    __shared__ sm_index warp_totals[4];
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    for (sm_index tile = blockIdx.x; tile < args.tiles; tile += gridDim.x) {
        const sm_index index = tile * blockDim.x + threadIdx.x;
        const bool selected = nonzero_selected(args, index);
        const sm_index sum = nonzero_prefix(selected, warp_totals);
        if (selected) {
            const sm_index row = args.offsets[tile] + sum - 1;
            if (row < args.capacity) {
                sm_index remaining = index;
                for (sm_index axis = args.rank; axis > 0; --axis) {
                    args.output[row * args.rank + axis - 1] = remaining % shape[axis - 1] + 1;
                    remaining /= shape[axis - 1];
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void sm_nonzero_pad(sm_nonzero_padding args)
{
    const sm_index count = *args.total;
    if (count >= args.capacity) return;
    SM_GRID_LOOP(index, (args.capacity - count) * args.rank) {
        args.output[count * args.rank + index] = 0;
    }
}
]]

return { declarations = declarations, kernels = kernels }
