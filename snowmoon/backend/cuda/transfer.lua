-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local cpu = require("snowmoon.backend.cpu.elementwise")
local cast = require("snowmoon.backend.cuda.cast")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

return function(output, _, inputs)
    local source = inputs[1]
    local count = source.count
    if count == 0 then
        return
    end
    local source_device, target_device = source.buffer.device, output.buffer.device
    local format = dtype.resolve(source.buffer.dtype)
    if layout.is_contiguous(source) then
        memory.copy(output.buffer.data, target_device, source.buffer.data + source.offset, source_device,
            count * format.bytes, source)
        return
    end
    if source_device == "cuda" and target_device == "cuda" then
        cast.forward(output, nil, inputs)
        return
    end

    local packed = memory.allocate(count, format, source_device)
    if source_device == "cuda" then
        cast.forward({ buffer = { data = packed, dtype = format.name }, count = count, offset = 0 }, nil, inputs)
    else
        cpu.pack(packed, source)
    end
    memory.copy(output.buffer.data, target_device, packed, source_device, count * format.bytes)
end
