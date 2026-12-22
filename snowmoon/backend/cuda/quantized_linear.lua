-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local input, packed, scales = unpack(inputs)
    local rank = #plan.batch_shape
    local args = ffi.new("sm_quantized_linear[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        packed = ffi.cast("const unsigned int *", packed.buffer.data), scales = scales.buffer.data,
        count = output.count, rank = rank, features = plan.features, outputs = plan.outputs,
        words = plan.words, groups = plan.groups, group_size = plan.group_size,
        input_stride = plan.input_stride,
    }})
    local metadata
    if rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, plan.batch_shape, plan.batch_strides)
    else
        metadata = compiler.metadata(plan.batch_shape, plan.batch_strides)
        args[0].metadata = metadata
    end
    local name = plan.bits == 4 and "sm_linear_int4" or "sm_linear_int8"
    compiler.enqueue(name, output.count * 32, args, output, { inputs, metadata })
end
