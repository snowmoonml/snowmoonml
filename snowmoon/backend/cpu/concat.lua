-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

return function(output, plan, inputs)
    local data, target_dtype = output.buffer.data, output.buffer.dtype
    local bytes = dtype.resolve(target_dtype).bytes
    for slot, input in ipairs(inputs) do
        if input.count > 0 then
            local source, source_dtype = input.buffer.data, input.buffer.dtype
            local target_offset = plan.segments[slot].offset
            if plan.segments[slot].contiguous then
                memory.copy(data + target_offset, "cpu", source + input.offset, "cpu", input.count * bytes, input)
            else
                local convert = dtype.copy_converter(source_dtype, target_dtype)
                for item = 0, input.count - 1 do
                    local from = layout.offset(item, input.shape, input.strides, input.offset)
                    local to = layout.offset(item, input.shape, output.strides, target_offset)
                    data[to] = convert(source[from])
                end
            end
        end
    end
end
