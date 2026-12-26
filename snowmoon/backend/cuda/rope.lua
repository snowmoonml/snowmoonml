-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local source = plan.explicit and inputs[1]
    local args = ffi.new("sm_rope_tables[1]", {{
        output = output.buffer.data,
        positions = source and source.buffer.data or nil,
        count = output.count / 2, width = plan.width, time = plan.time,
        position_offset = plan.offset, input_offset = source and source.offset or 0,
        batch_stride = plan.batch_stride, time_stride = plan.time_stride,
        index64 = source and source.buffer.dtype == "int64" and 1 or 0,
        base = plan.base, scaling = plan.scaling or 1,
        attention_factor = plan.attention or 1,
        yarn_factor = plan.yarn_factor or 1,
        yarn_low = plan.low or 0,
        yarn_high = plan.high or 0,
        yarn = plan.yarn and 1 or 0,
        float64 = output.buffer.dtype == "float64" and 1 or 0,
    }})
    compiler.enqueue("sm_rope_tables_kernel", output.count / 2, args, output, inputs)
end
