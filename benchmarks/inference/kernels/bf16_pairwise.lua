-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local compiler = require("snowmoon.backend.cuda.compiler")
local registry = require("snowmoon.ops.registry")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local kernels = require("snowmoon.backend.cuda.kernels")
local decl = [[
typedef struct {
    const unsigned short *a, *b;
    unsigned short *out;
    unsigned int count, repeat_width;
    int multiply;
} sm_bf16_pairwise_args;
]]
ffi.cdef(decl)
local launch
local function repeat_width(a, b)
    if layout.same_shape(a.shape, b.shape) then return 0 end
    if #b.shape == 1 and b.shape[1] == a.shape[#a.shape] then
        return a.count == b.count and 0 or b.shape[1]
    end
end

registry.define{
    name = "benchmark_bf16_pairwise", arity = 2, parameters = 1, internal = true, bfloat16 = true,
    shape = function(inputs, multiply)
        local a, b = unpack(inputs)
        local width = assert(repeat_width(a, b), "BF16 pairwise expects matching shapes or a trailing weight vector")
        return { shape = a.shape, multiply = multiply, repeat_width = width }
    end,
    forward = { cuda = function(out, plan, inputs)
        if out.count == 0 then return end
        if not launch then
            launch = compiler.specialized_enqueue(kernels.attention_preamble .. decl .. [[
__device__ unsigned short pairwise(unsigned short a, unsigned short b, int multiply) {
    const float lhs = decode_bfloat16(a), rhs = decode_bfloat16(b);
    return encode_bfloat16(multiply ? __fmul_rn(lhs, rhs) : __fadd_rn(lhs, rhs));
}

extern "C" __global__ void sm_bf16_pairwise(sm_bf16_pairwise_args args) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < args.count; i += gridDim.x * blockDim.x) {
        const unsigned int j = args.repeat_width ? i % args.repeat_width : i;
        args.out[i] = pairwise(args.a[i], args.b[j], args.multiply);
    }
}

__device__ unsigned int pairwise_word(unsigned int a, unsigned int b, int multiply) {
    return pairwise(a, b, multiply) | (unsigned(pairwise(a >> 16, b >> 16, multiply)) << 16);
}

extern "C" __global__ void sm_bf16_pairwise_vector(sm_bf16_pairwise_args args) {
    const auto* lhs = (const uint2*)args.a;
    const auto* rhs = (const uint2*)args.b;
    auto* out = (uint2*)args.out;
    const unsigned int width = args.repeat_width / 4;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < args.count / 4; i += gridDim.x * blockDim.x) {
        const uint2 a = lhs[i], b = rhs[width ? i % width : i];
        out[i] = uint2{pairwise_word(a.x, b.x, args.multiply), pairwise_word(a.y, b.y, args.multiply)};
    }
}
]])
        end
        local a, b = unpack(inputs)
        local args = ffi.new("sm_bf16_pairwise_args[1]", {{
            a = a.buffer.data + a.offset, b = b.buffer.data + b.offset, out = out.buffer.data,
            count = out.count, repeat_width = plan.repeat_width, multiply = plan.multiply and 1 or 0,
        }})
        local vectorized = out.count >= 1024 * 1024 and out.count % 4 == 0 and plan.repeat_width % 4 == 0
            and ffi.cast("uintptr_t", args[0].a) % 8 == 0 and ffi.cast("uintptr_t", args[0].b) % 8 == 0
        if vectorized then
            launch("sm_bf16_pairwise_vector", out.count / 4, args, out, inputs)
        else
            launch("sm_bf16_pairwise", out.count, args, out, inputs)
        end
    end },
}
return function(a, b, multiply)
    local as, bs = tensor.state(a), tensor.state(b)
    if as.buffer.device == "cuda" and bs.buffer.device == "cuda"
        and as.buffer.dtype == "bfloat16" and bs.buffer.dtype == "bfloat16"
        and as.count > 0 and as.count < 2 ^ 31 and repeat_width(as, bs) ~= nil
        and layout.is_contiguous(as) and layout.is_contiguous(bs)
        and precision.get("matmul") == "bfloat16" and precision.get("autocast") == "float32"
        and not precision.is_deterministic() and not capture.current() and not replay.current()
        and not tape.recording() and not registry.forward_active() then
        return registry.call("benchmark_bf16_pairwise", a, b, multiply)
    end
end
