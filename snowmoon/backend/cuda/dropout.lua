-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local layout = require("snowmoon.core.layout")

local function apply(output, plan, inputs, kernel, work)
    if output.count == 0 then return end
    local input = inputs[1]
    local args = ffi.new("sm_dropout[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        count = output.count, threshold = plan.threshold, seed = plan.seed or 0, scale = plan.scale,
        random_offset = plan.position or 0, key_low = plan.key_low or 0, key_high = plan.key_high or 0,
        float64 = output.buffer.dtype == "float64" and 1 or 0,
    }})
    local metadata
    if not layout.is_contiguous(input) then
        local rank = #input.shape
        args[0].rank = rank
        if rank <= 8 then
            compiler.pack_metadata(args[0].inline_metadata, input.shape, input.strides)
        else
            metadata = compiler.metadata(input.shape, input.strides)
            args[0].metadata = metadata
        end
    end
    compiler.enqueue(kernel, work, args, output, { inputs, metadata })
end

return {
    seeded = function(output, plan, inputs)
        apply(output, plan, inputs, "sm_dropout_kernel", output.count)
    end,
    philox = function(output, plan, inputs)
        apply(output, plan, inputs, "sm_philox_dropout_kernel", math.ceil(output.count / 4))
    end,
}
