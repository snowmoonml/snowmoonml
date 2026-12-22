-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local elementwise = require("snowmoon.backend.cpu.elementwise")
local layout = require("snowmoon.core.layout")

return function(output, _, inputs)
    local source = inputs[1]
    local target = output.buffer
    if target.dtype == source.buffer.dtype then
        elementwise.pack(target.data, source)
        return
    end
    local convert = dtype.copy_converter(source.buffer.dtype, target.dtype)
    for index = 0, output.count - 1 do
        local offset = layout.offset(index, source.shape, source.strides, source.offset)
        target.data[index] = convert(source.buffer.data[offset])
    end
end
