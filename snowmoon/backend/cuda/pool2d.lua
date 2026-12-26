-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local declaration = [[
typedef struct {
    const void *input;
    void *output;
    long long *winners;
    long long count, height, width, channels, out_h, out_w;
    long long kh, kw, sh, sw, ph, pw, strides[4];
    int maximum, include_padding, float64;
} sm_pool2d;
]]
ffi.cdef(declaration)

local source = declaration .. [=[
using index_t = long long;

__device__ index_t lower(index_t a, index_t b) { return a < b ? a : b; }
__device__ index_t upper(index_t a, index_t b) { return a > b ? a : b; }
__device__ double pool_load(const void *input, index_t index, int float64) {
    return float64 ? ((const double *)input)[index] : (double)((const float *)input)[index];
}
__device__ void pool_store(void *output, index_t index, double value, int float64) {
    if (float64) ((double *)output)[index] = value;
    else ((float *)output)[index] = (float)value;
}

__device__ index_t divisor(const sm_pool2d &a, index_t row, index_t col) {
    if (a.include_padding) {
        return (lower(a.height + a.ph, row + a.kh) - row)
            * (lower(a.width + a.pw, col + a.kw) - col);
    }
    return (lower(a.height, row + a.kh) - upper(0, row)) * (lower(a.width, col + a.kw) - upper(0, col));
}

extern "C" __global__ void pool_forward(const __grid_constant__ sm_pool2d a) {
    const index_t step = (index_t)blockDim.x * gridDim.x;
    for (index_t i = (index_t)blockIdx.x * blockDim.x + threadIdx.x; i < a.count; i += step) {
        const index_t c = i % a.channels, x = i / a.channels % a.out_w;
        const index_t y = i / a.channels / a.out_w % a.out_h, n = i / a.channels / a.out_w / a.out_h;
        const index_t row = y * a.sh - a.ph, col = x * a.sw - a.pw;
        const index_t base = n * a.strides[0] + c * a.strides[3];
        index_t winner = -1;
        double maximum = 0;
        double sum = 0;
        for (index_t iy = upper(0, row); iy < lower(a.height, row + a.kh); ++iy) {
            for (index_t ix = upper(0, col); ix < lower(a.width, col + a.kw); ++ix) {
                const double value = pool_load(a.input, base + iy * a.strides[1] + ix * a.strides[2], a.float64);
                if (a.maximum) {
                    if (winner == -1 || (!isnan(maximum) && (value > maximum || isnan(value)))) {
                        winner = iy * a.width + ix;
                        maximum = value;
                    }
                } else {
                    sum += value;
                }
            }
        }
        pool_store(a.output, i, a.maximum ? maximum : sum / divisor(a, row, col), a.float64);
        if (a.winners) a.winners[i] = winner;
    }
}

extern "C" __global__ void pool_backward(const __grid_constant__ sm_pool2d a) {
    const index_t step = (index_t)blockDim.x * gridDim.x;
    for (index_t i = (index_t)blockIdx.x * blockDim.x + threadIdx.x; i < a.count; i += step) {
        const index_t c = i % a.channels, ix = i / a.channels % a.width;
        const index_t iy = i / a.channels / a.width % a.height, n = i / a.channels / a.width / a.height;
        const index_t first_y = upper(0, (iy + a.ph - a.kh + a.sh) / a.sh);
        const index_t last_y = lower(a.out_h - 1, (iy + a.ph) / a.sh);
        const index_t first_x = upper(0, (ix + a.pw - a.kw + a.sw) / a.sw);
        const index_t last_x = lower(a.out_w - 1, (ix + a.pw) / a.sw);
        const index_t base = n * a.strides[0] + c * a.strides[3];
        double sum = 0;
        for (index_t y = first_y; y <= last_y; ++y) {
            for (index_t x = first_x; x <= last_x; ++x) {
                const double value = pool_load(a.input, base + y * a.strides[1] + x * a.strides[2], a.float64);
                if (a.maximum) {
                    const index_t at = ((n * a.out_h + y) * a.out_w + x) * a.channels + c;
                    if (a.winners[at] == iy * a.width + ix) sum += value;
                } else {
                    sum += value / divisor(a, y * a.sh - a.ph, x * a.sw - a.pw);
                }
            }
        }
        pool_store(a.output, i, sum, a.float64);
    }
}
]=]

local enqueue
local function run(kernel, output, plan, input)
    if output.count == 0 then return end
    local _, height, width, channels = unpack(plan.input_shape)
    local _, out_h, out_w = unpack(plan.shape)
    local args = ffi.new("sm_pool2d[1]", {{
        input = input.buffer.data and input.buffer.data + input.offset,
        output = output.buffer.data, winners = plan.winners and ffi.cast("long long *", plan.winners.buffer.data),
        count = output.count, height = height, width = width, channels = channels, out_h = out_h, out_w = out_w,
        kh = plan.kh, kw = plan.kw, sh = plan.sh, sw = plan.sw, ph = plan.ph, pw = plan.pw,
        strides = input.strides, maximum = plan.maximum and 1 or 0, include_padding = plan.include_padding and 1 or 0,
        float64 = output.buffer.dtype == "float64" and 1 or 0,
    }})
    enqueue = enqueue or compiler.specialized_enqueue(source)
    enqueue(kernel, output.count, args, output, { input, plan.winners })
end

return {
    forward = function(output, plan, inputs) run("pool_forward", output, plan, inputs[1]) end,
    backward = function(output, plan, gradient) run("pool_backward", output, plan, gradient) end,
}
