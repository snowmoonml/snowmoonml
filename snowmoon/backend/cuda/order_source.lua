-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local declarations = [[
typedef struct {
    const void *input;
    void *output;
    sm_index *scratch;
    const sm_index *previous, *metadata;
    sm_index rows, width, rank, input_stride, output_stride, selected, run_width, tile_width;
    int input_type, index64, descending;
    sm_index inline_metadata[16];
} sm_order;
]]

local kernels = [[
__device__ sm_index order_base(const sm_order &args, sm_index row)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    return position(row, shape, shape + args.rank, args.rank);
}

__device__ bool order_before(const sm_order &args, sm_index base, sm_index a, sm_index b)
{
    if (a == args.width) return false;
    if (b == args.width) return true;
    const sm_index left = base + a * args.input_stride;
    const sm_index right = base + b * args.input_stride;
    if (args.input_type == sm_int64) {
        const long long x = ((const long long *)args.input)[left], y = ((const long long *)args.input)[right];
        if (x == y) return a < b;
        return args.descending ? x > y : x < y;
    }
    if (args.input_type == sm_int32) {
        const int x = ((const int *)args.input)[left], y = ((const int *)args.input)[right];
        if (x == y) return a < b;
        return args.descending ? x > y : x < y;
    }
    if (args.input_type == sm_float64) {
        const double x = ((const double *)args.input)[left], y = ((const double *)args.input)[right];
        if (isnan(x)) return isnan(y) && a < b;
        if (isnan(y)) return true;
        if (x == y) return a < b;
        return args.descending ? x > y : x < y;
    }
    const float x = read_as_float(args.input, left, args.input_type);
    const float y = read_as_float(args.input, right, args.input_type);
    if (isnan(x)) return isnan(y) && a < b;
    if (isnan(y)) return true;
    if (x == y) return a < b;
    return args.descending ? x > y : x < y;
}

__device__ void order_emit(const sm_order &args, sm_index row, sm_index column, sm_index index)
{
    const sm_index stride = args.output_stride;
    const sm_index offset = (row / stride * args.selected + column) * stride + row % stride;
    if (args.index64) ((long long *)args.output)[offset] = index + 1;
    else ((int *)args.output)[offset] = (int)(index + 1);
}

extern "C" __global__ void sm_order_tiles(const __grid_constant__ sm_order args)
{
    __shared__ sm_index tile[128];
    const sm_index tiles = (args.width + args.tile_width - 1) / args.tile_width;
    const unsigned int lane = threadIdx.x;
    for (sm_index task = blockIdx.x; task < args.rows * tiles; task += gridDim.x) {
        const sm_index row = task / tiles, start = task % tiles * args.tile_width;
        const sm_index base = order_base(args, row), column = start + lane;
        if (lane < args.tile_width) tile[lane] = column < args.width ? column : args.width;
        __syncthreads();
        for (unsigned int size = 2; size <= args.tile_width; size *= 2) {
            for (unsigned int distance = size / 2; distance > 0; distance /= 2) {
                const unsigned int peer = lane ^ distance;
                if (lane < peer && peer < args.tile_width) {
                    const sm_index a = tile[lane], b = tile[peer];
                    const bool reverse = (lane & size) != 0;
                    if (reverse ? order_before(args, base, a, b) : order_before(args, base, b, a)) {
                        tile[lane] = b;
                        tile[peer] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (lane < args.tile_width && column < args.width) {
            if (args.scratch) args.scratch[row * args.width + column] = tile[lane];
            else if (column < args.selected) order_emit(args, row, column, tile[lane]);
        }
        __syncthreads();
    }
}

extern "C" __global__ void sm_order_merge(const __grid_constant__ sm_order args)
{
    SM_GRID_LOOP(item, args.rows * args.width) {
        const sm_index row = item / args.width, column = item % args.width;
        const sm_index start = column / (2 * args.run_width) * (2 * args.run_width);
        const sm_index middle = min(start + args.run_width, args.width);
        const sm_index end = min(start + 2 * args.run_width, args.width);
        const bool left = column < middle;
        const sm_index other = left ? middle : start;
        sm_index low = other, high = left ? end : middle;
        const sm_index index = args.previous[item], base = order_base(args, row);
        while (low < high) {
            const sm_index probe = low + (high - low) / 2;
            if (order_before(args, base, args.previous[row * args.width + probe], index)) low = probe + 1;
            else high = probe;
        }
        const sm_index result = column - (left ? start : middle) + low - other + start;
        if (args.scratch) args.scratch[row * args.width + result] = index;
        else if (result < args.selected) order_emit(args, row, result, index);
    }
}
]]

return { declarations = declarations, kernels = kernels }
