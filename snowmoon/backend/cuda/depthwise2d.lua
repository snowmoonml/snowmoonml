-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local memory = require("snowmoon.core.memory")

local declaration = [[
typedef struct {
    const float *input, *weight, *gradient;
    float *output;
    double *partials;
    long long pixels, height, width, channels, tiles, gradient_strides[4];
} sm_depthwise2d;
]]
ffi.cdef(declaration)

local source = declaration .. [=[
using index_t = long long;

__device__ index_t gradient_offset(const sm_depthwise2d &a, index_t n, index_t y, index_t x, index_t c) {
    return n * a.gradient_strides[0] + y * a.gradient_strides[1] + x * a.gradient_strides[2] + c * a.gradient_strides[3];
}

template<bool backward>
__device__ void convolve(const sm_depthwise2d &a) {
    const index_t step = (index_t)blockDim.x * gridDim.x;
    const index_t count = a.pixels * a.channels;
    for (index_t i = (index_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
        const index_t c = i % a.channels, pixel = i / a.channels;
        const index_t x = pixel % a.width, y = pixel / a.width % a.height;
        const index_t n = pixel / a.width / a.height;
        float sum = 0;
        for (int ky = 0; ky < 3; ++ky) {
            const index_t row = y + (backward ? 1 - ky : ky - 1);
            for (int kx = 0; kx < 3; ++kx) {
                const index_t col = x + (backward ? 1 - kx : kx - 1);
                const bool inside = row >= 0 && row < a.height && col >= 0 && col < a.width;
                const float w = a.weight[c * 9 + ky * 3 + kx];
                if (backward) {
                    if (inside) sum = fmaf(a.gradient[gradient_offset(a, n, row, col, c)], w, sum);
                } else {
                    const float value = inside ? a.input[((n * a.height + row) * a.width + col) * a.channels + c] : 0;
                    sum = fmaf(value, w, sum);
                }
            }
        }
        a.output[i] = sum;
    }
}

extern "C" __global__ void depthwise_forward(const __grid_constant__ sm_depthwise2d a) { convolve<false>(a); }
extern "C" __global__ void depthwise_input_grad(const __grid_constant__ sm_depthwise2d a) { convolve<true>(a); }

extern "C" __global__ void depthwise_weight_partials(const __grid_constant__ sm_depthwise2d a) {
    __shared__ double partial[4][32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const index_t channel_tiles = (a.channels + 31) / 32;
    for (index_t job = blockIdx.x; job < 9 * a.tiles * channel_tiles; job += gridDim.x) {
        const index_t channel = (job % channel_tiles) * 32 + lane;
        const index_t tap = job / channel_tiles % 9, tile = job / channel_tiles / 9;
        const index_t start = tile * 256, end = min(start + 256, a.pixels);
        double sum = 0;
        if (channel < a.channels) {
            for (index_t pixel = start + warp; pixel < end; pixel += 4) {
                const index_t x = pixel % a.width, y = pixel / a.width % a.height;
                const index_t n = pixel / a.width / a.height;
                const index_t row = y + tap / 3 - 1, col = x + tap % 3 - 1;
                const bool inside = row >= 0 && row < a.height && col >= 0 && col < a.width;
                const float input = inside ? a.input[((n * a.height + row) * a.width + col) * a.channels + channel] : 0;
                const float grad = a.gradient[gradient_offset(a, n, y, x, channel)];
                sum += (double)input * grad;
            }
        }
        partial[warp][lane] = sum;
        __syncthreads();
        if (warp == 0 && channel < a.channels) {
            a.partials[(tile * 9 + tap) * a.channels + channel] =
                (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
        }
        __syncthreads();
    }
}

extern "C" __global__ void depthwise_weight_finish(const __grid_constant__ sm_depthwise2d a) {
    const index_t step = (index_t)blockDim.x * gridDim.x;
    for (index_t i = (index_t)blockIdx.x * blockDim.x + threadIdx.x; i < a.channels * 9; i += step) {
        const index_t tap = i / a.channels, channel = i % a.channels;
        double sum = 0;
        for (index_t tile = 0; tile < a.tiles; ++tile) sum += a.partials[(tile * 9 + tap) * a.channels + channel];
        a.output[channel * 9 + tap] = (float)sum;
    }
}
]=]

local enqueue
local function pointer(state)
    return state and state.buffer.data and state.buffer.data + state.offset
end

local function arguments(output, input, weight, gradient, shape)
    enqueue = enqueue or compiler.specialized_enqueue(source)
    local batch, height, width, channels = unpack(shape)
    return ffi.new("sm_depthwise2d[1]", {{ input = pointer(input), weight = pointer(weight),
        gradient = pointer(gradient), output = output.buffer.data,
        pixels = batch * height * width, height = height, width = width, channels = channels,
        gradient_strides = gradient and gradient.strides }})
end

local cuda = {}
local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }

function cuda.forward(output, plan, inputs)
    if output.count == 0 then return end
    local args = arguments(output, inputs[1], inputs[2], nil, plan.shape)
    enqueue("depthwise_forward", output.count, args, output, inputs)
end

function cuda.input_gradient(output, weight, gradient, shape)
    if output.count == 0 then return end
    local args = arguments(output, nil, weight, gradient, shape)
    enqueue("depthwise_input_grad", output.count, args, output, { weight, gradient })
end

function cuda.weight_gradient(output, input, gradient, shape)
    if input.count == 0 then
        memory.zero(output.buffer.data, "cuda", output.count * 4)
        return
    end
    local args = arguments(output, input, nil, gradient, shape)
    local tiles = math.ceil(input.count / shape[4] / 256)
    local partials = memory.allocate(tiles * output.count, double, "cuda")
    args[0].tiles, args[0].partials = tiles, partials
    local owners = { input, gradient, partials }
    enqueue("depthwise_weight_partials", tiles * 9 * math.ceil(shape[4] / 32) * compiler.block_threads, args, output, owners)
    enqueue("depthwise_weight_finish", output.count, args, output, owners)
end

return cuda
