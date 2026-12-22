-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local ctc_shape = require("snowmoon.ops.ctc_shape")
local tensor = require("snowmoon.core.tensor")

return function(logits, lengths, blank, count_blanks)
    capture.require_eager("CTC decoding reads tensor values")
    local state = tensor.state(logits)
    local plan = ctc_shape(state, lengths, blank)
    if state.buffer.device ~= "cpu" then state = tensor.state(logits:to("cpu")) end
    local data, strides = state.buffer.data, state.strides
    local sequences, blank_counts = {}, count_blanks and {} or nil
    for batch, frames in ipairs(plan.frames) do
        local sequence, previous, blanks = {}, plan.blank, 0
        local offset = state.offset + (batch - 1) * strides[1]
        for frame = 0, frames - 1 do
            local base = offset + frame * strides[2]
            local chosen, best = 1, data[base]
            for class = 2, plan.classes do
                local value = data[base + (class - 1) * strides[3]]
                if value > best then chosen, best = class, value end
            end
            if chosen == plan.blank then
                if blank_counts then blanks = blanks + 1 end
            elseif chosen ~= previous then
                sequence[#sequence + 1] = chosen
            end
            previous = chosen
        end
        sequences[batch] = sequence
        if blank_counts then blank_counts[batch] = blanks end
    end
    if blank_counts then return sequences, blank_counts end
    return sequences
end
