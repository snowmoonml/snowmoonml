local capture = require("snowmoon.core.capture")
local ctc_shape = require("snowmoon.ops.ctc_shape")
local tensor = require("snowmoon.core.tensor")

return function(logits, lengths, blank)
    capture.require_eager("CTC decoding reads tensor values")
    local state = tensor.state(logits)
    local plan = ctc_shape(state, lengths, blank)
    if state.buffer.device ~= "cpu" then state = tensor.state(logits:to("cpu")) end
    local data, strides = state.buffer.data, state.strides
    local sequences = {}
    for batch, frames in ipairs(plan.frames) do
        local sequence, previous = {}, plan.blank
        local offset = state.offset + (batch - 1) * strides[1]
        for frame = 0, frames - 1 do
            local base = offset + frame * strides[2]
            local chosen, best = 1, data[base]
            for class = 2, plan.classes do
                local value = data[base + (class - 1) * strides[3]]
                if value > best then chosen, best = class, value end
            end
            if chosen ~= previous and chosen ~= plan.blank then sequence[#sequence + 1] = chosen end
            previous = chosen
        end
        sequences[batch] = sequence
    end
    return sequences
end
