-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local rms_norm = { max_width = 512 }
local float32 = dtype.resolve("float32")

local function arguments(output, plan, input, weight, gradient, dweight)
    return ffi.new("sm_rms_norm[1]", {{
        output = output.buffer.data,
        inv = plan.inv,
        dweight = dweight and dweight.buffer.data or nil,
        input = input.buffer.data + input.offset,
        weight = weight and weight.buffer.data + weight.offset or nil,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        weight_bfloat16 = weight and weight.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function rms_norm.forward(output, plan, inputs)
    local wide_row = plan.inv == nil and inputs[2] == nil and plan.rows <= 4
        and plan.width >= 2048 and plan.width <= 4096 and compiler.block_threads == 128
        and inputs[1].buffer.dtype == "bfloat16" and output.buffer.dtype == "bfloat16"
    local kernel = wide_row and "sm_rms_norm_forward_wide_row" or "sm_rms_norm_forward"
    local threads = wide_row and compiler.block_threads or 32
    compiler.enqueue(kernel, plan.rows * threads,
        arguments(output, plan, inputs[1], inputs[2]), output, { inputs, plan })
end

function rms_norm.forward_tracked(output, plan, inputs)
    plan.inv = memory.allocate(plan.rows, float32, "cuda")
    rms_norm.forward(output, plan, inputs)
end

function rms_norm.supports_bf16_round_weight()
    return compiler.block_threads == 128
end

function rms_norm.forward_bf16_round_weight(output, plan, inputs)
    compiler.enqueue("sm_rms_norm_forward_wide_weighted", plan.rows * compiler.block_threads,
        arguments(output, plan, inputs[1], inputs[2]), output, inputs)
end

function rms_norm.backward_input(output, plan, gradient, input, weight)
    compiler.enqueue("sm_rms_norm_backward", plan.rows * 32,
        arguments(output, plan, input, weight, gradient), output, { gradient, input, weight, plan })
end

function rms_norm.backward_weight(output, plan, gradient, input, weight)
    compiler.enqueue("sm_rms_norm_weight_backward", plan.width,
        arguments(output, plan, input, weight, gradient, output), output, { gradient, input, weight, plan })
end

return rms_norm
