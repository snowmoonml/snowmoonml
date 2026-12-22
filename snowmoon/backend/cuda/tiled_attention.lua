-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local kernels = require("snowmoon.backend.cuda.kernels")
local runtime = require("snowmoon.backend.cuda.runtime")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local declarations = [[
typedef struct { const float *data; unsigned long long strides[4]; } sm_tiled_view;
typedef struct {
    sm_tiled_view views[3];
    unsigned short *packed[3], *packed_gradient;
    float *output, *lse, *delta, *gradients[3];
    int time, padded, groups, heads, normalize_weights, row_sum;
    float scale, dropout_scale;
    unsigned int seed, threshold;
} sm_tiled_args;
]]
ffi.cdef(declarations)

local tiled = {}
local launch
local float32, bfloat16 = dtype.resolve("float32"), dtype.resolve("bfloat16")

function tiled.supported()
    local api = runtime.load()
    api.architecture = api.architecture or compiler.target(api.nvrtc, api.capability)
    return api.architecture >= 80
end

local function enqueue(name, work, args, output, inputs)
    if not launch then
        assert(tiled.supported(), "tiled BF16 attention requires an Ampere or newer CUDA target")
        local source = require("snowmoon.backend.cuda.tiled_attention_source")
        launch = compiler.specialized_enqueue(kernels.attention_preamble .. declarations .. source)
    end
    return launch(name, work, args, output, inputs)
end

local function view(destination, input)
    destination.data = input.buffer.data + input.offset
    for axis, stride in ipairs(input.strides) do destination.strides[axis - 1] = stride end
end

local function arguments(plan)
    local arg = ffi.new("sm_tiled_args[1]")
    local state = arg[0]
    state.time, state.padded, state.heads, state.groups = plan.time, plan.padded, plan.heads, plan.groups
    state.normalize_weights = plan.normalize and 1 or 0
    state.row_sum = plan.row_sum and 1 or 0
    state.scale, state.dropout_scale = plan.scale, plan.dropout.scale
    state.seed, state.threshold = plan.dropout.seed, plan.dropout.threshold
    state.lse = plan.lse
    for i, buffer in ipairs(plan.packed) do state.packed[i - 1] = buffer end
    return arg
end

function tiled.forward(output, plan, inputs)
    local rows = plan.groups * plan.padded
    plan.packed = {
        memory.allocate(rows * 64, bfloat16, "cuda"),
        memory.allocate(rows * 64, bfloat16, "cuda"),
        memory.allocate(rows * 64, bfloat16, "cuda"),
    }
    plan.lse = memory.allocate(rows, float32, "cuda")
    local args = arguments(plan)
    args[0].output = output.buffer.data
    for i, input in ipairs(inputs) do view(args[0].views[i - 1], input) end
    enqueue("sm_tiled_pack", rows * 64, args, plan, inputs)
    enqueue("sm_tiled_forward", rows * 2, args, output, plan)
end

function tiled.backward(outputs, plan, gradient, output)
    local rows = plan.groups * plan.padded
    local packed = memory.allocate(rows * 64, bfloat16, "cuda")
    local delta = memory.allocate(rows, float32, "cuda")
    local args = arguments(plan)
    view(args[0].views[0], gradient)
    args[0].output = output.buffer.data
    args[0].packed_gradient, args[0].delta = packed, delta
    for i, result in ipairs(outputs) do args[0].gradients[i - 1] = result.buffer.data end
    enqueue("sm_tiled_pack_gradient", rows * 32, args, { packed, delta }, { gradient, output })
    local saved = { plan, packed, delta }
    if plan.row_sum then enqueue("sm_tiled_softmax_row_sum", rows * 2, args, delta, saved) end
    enqueue("sm_tiled_backward_query", rows * 2, args, outputs, saved)
    enqueue("sm_tiled_backward_key_value", rows * 2, args, outputs, saved)
end

return tiled
