-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local rope_apply = {}

local function arguments(output, plan, input, tables, gradient)
    local table_shape = tables.shape
    return ffi.new("sm_rope_apply[1]", {{
        output = output.buffer.data,
        input = input.buffer.data + input.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        tables = tables.buffer.data + tables.offset,
        count = plan.batch * plan.heads * plan.time * plan.half,
        time = plan.time, width = plan.width, half = plan.half,
        heads = plan.heads, batch = plan.batch,
        input_offset = 0,
        input_batch_stride = input.strides[1], input_head_stride = input.strides[2],
        input_time_stride = input.strides[3], input_depth_stride = input.strides[4],
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
        table_offset = 0,
        table_batch_stride = #table_shape == 3 and tables.strides[1] or 0,
        table_time_stride = tables.strides[#table_shape - 1],
        explicit_table = plan.explicit and 1 or 0,
        interleaved = plan.mode == 1 and 1 or 0,
        backward = gradient and 1 or 0,
    }})
end

function rope_apply.forward(output, plan, inputs)
    compiler.enqueue("sm_rope_apply_kernel", plan.batch * plan.heads * plan.time * plan.half,
        arguments(output, plan, inputs[1], inputs[2]), output, { inputs, plan })
end

function rope_apply.backward(output, plan, gradient, input, tables)
    compiler.enqueue("sm_rope_apply_kernel", plan.batch * plan.heads * plan.time * plan.half,
        arguments(output, plan, input, tables, gradient), output, { gradient, input, tables, plan })
end

return rope_apply
