-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local declaration = [[
typedef struct {
    const void *input;
    void *output;
    long long *winners;
    long long count, channels, divisor;
    long long volume[3], grid[3], kernel[3], stride[3], padding[3], dilation[3], input_strides[8];
    int narrow, maximum, include_padding, adaptive, float64;
} sm_volume;
]]
ffi.cdef(declaration)

local source = declaration .. [=[
using Index = long long;

struct Position { Index n, z, y, x; };

__device__ Position coordinates(Index index, const Index *shape) {
    const Index x = index % shape[2];
    index /= shape[2];
    const Index y = index % shape[1];
    index /= shape[1];
    return {index / shape[0], index % shape[0], y, x};
}

__device__ Index lower(Index a, Index b) { return a < b ? a : b; }
__device__ Index upper(Index a, Index b) { return a > b ? a : b; }

struct Range { Index first, last; };

__device__ Range covers(Index point, const sm_volume &a, int axis) {
    const Index span = (a.kernel[axis] - 1) * a.dilation[axis] + 1;
    const Index padded = point + a.padding[axis];
    return {upper(0, (padded - span + a.stride[axis]) / a.stride[axis]),
        lower(a.grid[axis] - 1, padded / a.stride[axis])};
}

#define VOLUME_LOOP(i) \
    for (Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x; i < a.count; i += (Index)blockDim.x * gridDim.x)

extern "C" __global__ void volume_unfold(const __grid_constant__ sm_volume a) {
    const Index *s = a.input_strides;
    VOLUME_LOOP(i) {
        Index remaining = i / a.channels;
        const Index kx = remaining % a.kernel[2]; remaining /= a.kernel[2];
        const Index ky = remaining % a.kernel[1]; remaining /= a.kernel[1];
        const Index kz = remaining % a.kernel[0]; remaining /= a.kernel[0];
        const Position p = coordinates(remaining, a.grid);
        const Index z = p.z * a.stride[0] - a.padding[0] + kz * a.dilation[0];
        const Index y = p.y * a.stride[1] - a.padding[1] + ky * a.dilation[1];
        const Index x = p.x * a.stride[2] - a.padding[2] + kx * a.dilation[2];
        const bool valid = z >= 0 && z < a.volume[0] && y >= 0 && y < a.volume[1] && x >= 0 && x < a.volume[2];
        const Index at = p.n * s[0] + z * s[1] + y * s[2] + x * s[3] + i % a.channels * s[4];
        if (a.float64) ((double *)a.output)[i] = valid ? ((const double *)a.input)[at] : 0.0;
        else if (a.narrow) ((unsigned short *)a.output)[i] = valid ? ((const unsigned short *)a.input)[at] : 0;
        else ((float *)a.output)[i] = valid ? ((const float *)a.input)[at] : 0;
    }
}

extern "C" __global__ void volume_fold(const __grid_constant__ sm_volume a) {
    const Index *s = a.input_strides;
    const float *input = (const float *)a.input;
    const double *wide_input = (const double *)a.input;
    VOLUME_LOOP(i) {
        const Position p = coordinates(i / a.channels, a.volume);
        const Range ds = covers(p.z, a, 0), hs = covers(p.y, a, 1), ws = covers(p.x, a, 2);
        const Index base = p.n * s[0] + i % a.channels * s[7];
        double sum = 0;
        for (Index z = ds.first; z <= ds.last; ++z) {
            const Index kz = p.z + a.padding[0] - z * a.stride[0];
            if (kz % a.dilation[0]) continue;
            const Index plane = base + z * s[1] + (kz / a.dilation[0]) * s[4];
            for (Index y = hs.first; y <= hs.last; ++y) {
                const Index ky = p.y + a.padding[1] - y * a.stride[1];
                if (ky % a.dilation[1]) continue;
                const Index row = plane + y * s[2] + (ky / a.dilation[1]) * s[5];
                for (Index x = ws.first; x <= ws.last; ++x) {
                    const Index kx = p.x + a.padding[2] - x * a.stride[2];
                    if (kx % a.dilation[2] == 0) {
                        const Index at = row + x * s[3] + (kx / a.dilation[2]) * s[6];
                        sum += a.float64 ? wide_input[at] : (double)input[at];
                    }
                }
            }
        }
        if (a.float64) ((double *)a.output)[i] = sum;
        else ((float *)a.output)[i] = (float)sum;
    }
}

__device__ Range adaptive_bounds(Index index, Index input, Index output) {
    return {index * input / output, ((index + 1) * input - 1) / output};
}

__device__ Range pool_bounds(const sm_volume &a, Index index, int axis) {
    if (a.adaptive) return adaptive_bounds(index, a.volume[axis], a.grid[axis]);
    const Index origin = index * a.stride[axis] - a.padding[axis];
    const Index dilation = a.dilation[axis];
    const Index first = origin + upper(0, (-origin + dilation - 1) / dilation) * dilation;
    const Index last = origin + lower(a.kernel[axis] - 1, (a.volume[axis] - 1 - origin) / dilation) * dilation;
    return {first, last};
}

__device__ Range pool_covers(const sm_volume &a, Index point, int axis) {
    if (a.adaptive) return adaptive_bounds(point, a.grid[axis], a.volume[axis]);
    return covers(point, a, axis);
}

__device__ Index divisor(const sm_volume &a, Index z, Index y, Index x) {
    if (a.divisor) return a.divisor;
    const Index position[3] = {z, y, x};
    Index result = 1;
    for (int axis = 0; axis < 3; ++axis) {
        if (a.adaptive) {
            const Range bin = pool_bounds(a, position[axis], axis);
            result *= bin.last - bin.first + 1;
        } else {
            const Index origin = position[axis] * a.stride[axis] - a.padding[axis];
            const Index pad = a.include_padding ? a.padding[axis] : 0;
            result *= lower(a.volume[axis] + pad, origin + a.kernel[axis]) - upper(-pad, origin);
        }
    }
    return result;
}

extern "C" __global__ void volume_pool(const __grid_constant__ sm_volume a) {
    const Index *s = a.input_strides;
    if (a.float64) {
        const double *input = (const double *)a.input;
        VOLUME_LOOP(i) {
            const Position p = coordinates(i / a.channels, a.grid);
            const Range ds = pool_bounds(a, p.z, 0), hs = pool_bounds(a, p.y, 1), ws = pool_bounds(a, p.x, 2);
            const Index base = p.n * s[0] + i % a.channels * s[4];
            double maximum = -1.0 / 0.0;
            Index winner = -1;
            double sum = 0;
            for (Index iz = ds.first; iz <= ds.last; iz += a.dilation[0]) {
                for (Index iy = hs.first; iy <= hs.last; iy += a.dilation[1]) {
                    const Index row = base + iz * s[1] + iy * s[2];
                    for (Index ix = ws.first; ix <= ws.last; ix += a.dilation[2]) {
                        const double value = input[row + ix * s[3]];
                        if (a.maximum) {
                            if (winner == -1 || (!isnan(maximum) && (value > maximum || isnan(value)))) {
                                maximum = value;
                                winner = (iz * a.volume[1] + iy) * a.volume[2] + ix;
                            }
                        } else sum += value;
                    }
                }
            }
            ((double *)a.output)[i] = a.maximum ? maximum : sum / divisor(a, p.z, p.y, p.x);
            if (a.winners) a.winners[i] = winner;
        }
        return;
    }
    const float *input = (const float *)a.input;
    VOLUME_LOOP(i) {
        const Position p = coordinates(i / a.channels, a.grid);
        const Range ds = pool_bounds(a, p.z, 0), hs = pool_bounds(a, p.y, 1), ws = pool_bounds(a, p.x, 2);
        const Index base = p.n * s[0] + i % a.channels * s[4];
        float maximum = -1.0f / 0.0f;
        Index winner = -1;
        double sum = 0;
        for (Index iz = ds.first; iz <= ds.last; iz += a.dilation[0]) {
            for (Index iy = hs.first; iy <= hs.last; iy += a.dilation[1]) {
                const Index row = base + iz * s[1] + iy * s[2];
                for (Index ix = ws.first; ix <= ws.last; ix += a.dilation[2]) {
                    const float value = input[row + ix * s[3]];
                    if (a.maximum) {
                        if (winner == -1 || (!isnan(maximum) && (value > maximum || isnan(value)))) {
                            maximum = value;
                            winner = (iz * a.volume[1] + iy) * a.volume[2] + ix;
                        }
                    } else sum += value;
                }
            }
        }
        ((float *)a.output)[i] = a.maximum ? maximum : (float)(sum / divisor(a, p.z, p.y, p.x));
        if (a.winners) a.winners[i] = winner;
    }
}

extern "C" __global__ void volume_pool_backward(const __grid_constant__ sm_volume a) {
    const Index *s = a.input_strides;
    if (a.float64) {
        const double *input = (const double *)a.input;
        VOLUME_LOOP(i) {
            const Position p = coordinates(i / a.channels, a.volume);
            const Range ds = pool_covers(a, p.z, 0), hs = pool_covers(a, p.y, 1), ws = pool_covers(a, p.x, 2);
            const Index c = i % a.channels;
            const Index base = p.n * s[0] + c * s[4];
            const Index point = (p.z * a.volume[1] + p.y) * a.volume[2] + p.x;
            double sum = 0;
            for (Index z = ds.first; z <= ds.last; ++z) {
                for (Index y = hs.first; y <= hs.last; ++y) {
                    const Index row = base + z * s[1] + y * s[2];
                    for (Index x = ws.first; x <= ws.last; ++x) {
                        const double value = input[row + x * s[3]];
                        if (a.maximum) {
                            const Index at = ((p.n * a.grid[0] + z) * a.grid[1] * a.grid[2] + y * a.grid[2] + x) * a.channels + c;
                            if (a.winners[at] == point) sum += value;
                        } else {
                            sum += value / divisor(a, z, y, x);
                        }
                    }
                }
            }
            ((double *)a.output)[i] = sum;
        }
        return;
    }
    const float *input = (const float *)a.input;
    VOLUME_LOOP(i) {
        const Position p = coordinates(i / a.channels, a.volume);
        const Range ds = pool_covers(a, p.z, 0), hs = pool_covers(a, p.y, 1), ws = pool_covers(a, p.x, 2);
        const Index c = i % a.channels;
        const Index base = p.n * s[0] + c * s[4];
        const Index point = (p.z * a.volume[1] + p.y) * a.volume[2] + p.x;
        double sum = 0;
        for (Index z = ds.first; z <= ds.last; ++z) {
            for (Index y = hs.first; y <= hs.last; ++y) {
                const Index row = base + z * s[1] + y * s[2];
                for (Index x = ws.first; x <= ws.last; ++x) {
                    const double value = input[row + x * s[3]];
                    if (a.maximum) {
                        const Index at = ((p.n * a.grid[0] + z) * a.grid[1] * a.grid[2] + y * a.grid[2] + x) * a.channels + c;
                        if (a.winners[at] == point) sum += value;
                    } else {
                        sum += value / divisor(a, z, y, x);
                    }
                }
            }
        }
        ((float *)a.output)[i] = (float)sum;
    }
}
]=]

local enqueue
local function run(kernel, output, plan, input)
    if output.count == 0 then return end
    local args = ffi.new("sm_volume[1]", {{
        input = input.buffer.data and input.buffer.data + input.offset, output = output.buffer.data,
        winners = plan.winners and ffi.cast("long long *", plan.winners.buffer.data),
        count = output.count, channels = plan.channels, divisor = plan.divisor or 0,
        volume = plan.volume, grid = plan.grid, kernel = plan.kernel, stride = plan.stride,
        padding = plan.padding, dilation = plan.dilation, input_strides = input.strides,
        narrow = input.buffer.dtype == "bfloat16" and 1 or 0, maximum = plan.maximum and 1 or 0,
        include_padding = plan.include_padding and 1 or 0, adaptive = plan.adaptive and 1 or 0,
        float64 = input.buffer.dtype == "float64" and 1 or 0,
    }})
    enqueue = enqueue or compiler.specialized_enqueue(source)
    enqueue(kernel, output.count, args, output, { input, plan.winners })
end

return {
    unfold = function(output, plan, inputs) run("volume_unfold", output, plan, inputs[1]) end,
    fold = function(output, plan, inputs) run("volume_fold", output, plan, inputs[1]) end,
    pool = function(output, plan, inputs) run("volume_pool", output, plan, inputs[1]) end,
    pool_backward = function(output, plan, gradient) run("volume_pool_backward", output, plan, gradient) end,
}
