-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")

return function(input, lengths, blank)
    assert(input and #input.shape == 3 and input.shape[1] > 0 and input.shape[3] > 0
        and (input.buffer.dtype == "float32" or input.buffer.dtype == "float64"),
        "CTC expects float32 or float64 logits shaped [batch, time, classes]")
    local batch, time, classes = unpack(input.shape)
    if blank == nil then blank = 1 end
    layout.index(blank, classes, "CTC blank")
    if lengths ~= nil then
        assert(layout.dense_length(lengths, "CTC input lengths") == batch, "CTC needs one input length per sample")
    end
    local frames = {}
    for index = 1, batch do
        local count = lengths and lengths[index] or time
        assert(count >= 0 and count <= time and count % 1 == 0, "CTC input length out of range")
        frames[index] = count
    end
    return { shape = {}, time = time, classes = classes, blank = blank, frames = frames }
end
