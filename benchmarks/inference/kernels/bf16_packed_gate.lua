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
local helpers = require("snowmoon.backend.cuda.kernels.helpers")

local declaration = [[
typedef struct {
    const unsigned short *packed, *lookup;
    unsigned short *output;
    unsigned int count, width;
} sm_benchmark_packed_gate_args;
]]
ffi.cdef(declaration)
local launch, lookup
local enabled = os.getenv("SMOLLM_FAST_GATE") ~= "0"

-- One entry for each BF16 bit pattern. The lookup preserves the existing SiLU
-- implementation's intermediate FP32 rounding and its BF16 output rounding.
local source = kernels.pointwise_preamble .. helpers.bfloat16_helpers .. declaration .. [=[
extern "C" __global__ void sm_benchmark_gate_lookup(sm_benchmark_packed_gate_args args) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count)
        args.output[i] = encode_bfloat16((float)silu(decode_bfloat16((unsigned short)i)));
}

extern "C" __global__ void sm_benchmark_packed_gate(sm_benchmark_packed_gate_args args) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < args.count; i += gridDim.x * blockDim.x) {
        const unsigned int row = i / args.width;
        const unsigned int gate = i + row * args.width;
        const float activated = decode_bfloat16(args.lookup[args.packed[gate]]);
        const float up = decode_bfloat16(args.packed[gate + args.width]);
        args.output[i] = encode_bfloat16(__fmul_rn(activated, up));
    }
}
]=]

registry.define{
    name = "benchmark_packed_gate_lookup", arity = 1, internal = true, bfloat16 = true,
    shape = function() return { shape = { 65536 }, dtype = "bfloat16" } end,
    forward = { cuda = function(output, _, inputs)
        launch = launch or compiler.specialized_enqueue(source)
        local args = ffi.new("sm_benchmark_packed_gate_args[1]", {{
            output = output.buffer.data, count = output.count,
        }})
        launch("sm_benchmark_gate_lookup", output.count, args, output, inputs)
    end },
}

registry.define{
    name = "benchmark_packed_gate", arity = 2, internal = true, bfloat16 = true,
    shape = function(inputs)
        local shape = layout.copy(inputs[1].shape)
        local width = shape[#shape] / 2
        shape[#shape] = width
        return { shape = shape, width = width, dtype = "bfloat16" }
    end,
    forward = { cuda = function(output, plan, inputs)
        local packed, lut = unpack(inputs)
        local args = ffi.new("sm_benchmark_packed_gate_args[1]", {{
            output = output.buffer.data, packed = packed.buffer.data + packed.offset,
            lookup = lut.buffer.data, count = output.count, width = plan.width,
        }})
        launch("sm_benchmark_packed_gate", output.count, args, output, inputs)
    end },
}

return function(value)
    if not enabled then return end
    local state = tensor.state(value)
    local width = state.shape[#state.shape]
    if state.buffer.device == "cuda" and state.buffer.dtype == "bfloat16" and width % 2 == 0
        and state.count > 0 and state.count < 2 ^ 32 and layout.is_contiguous(state)
        and precision.get("matmul") == "bfloat16" and precision.get("autocast") == "float32"
        and precision.get("activations") == "float32" and not precision.is_deterministic()
        and not capture.current() and not replay.current() and not tape.recording() and not registry.forward_active() then
        lookup = lookup or registry.call("benchmark_packed_gate_lookup", value)
        return registry.call("benchmark_packed_gate", value, lookup)
    end
end
