-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

local function mask_padding(inputs, lengths)
    local batch, time = unpack(inputs:shape())
    local encoded, padded = {}, false
    assert(#lengths == batch, "expected one input length per utterance")
    for row = 1, batch do
        local length = lengths[row]
        assert(type(length) == "number" and length >= 0 and length <= time and length % 1 == 0,
            "invalid speech input length")
        encoded[row] = math.ceil(length / 2)
        padded = padded or length < time
    end
    if not padded then return inputs, encoded end
    local mask = {}
    for _, length in ipairs(lengths) do
        for frame = 1, time do mask[#mask + 1] = frame <= length and 1 or 0 end
    end
    local valid = sm.tensor(mask, { batch, time, 1 }, { device = inputs:device() })
    return sm.where(valid, inputs, 0), encoded
end

return function(bands, classes, device, observe)
    local width = 64
    local stem = sm.nn.Conv1d(bands, width, 25, { stride = 2, padding = 12, seed = 109, device = device })
    local first = sm.nn.Linear(width, width, 113, device)
    local second = sm.nn.Linear(width, width, 127, device)
    local classifier = sm.nn.Linear(width, classes, 137, device)
    local relu = sm.nn.ReLU()
    return sm.nn.Module(function(_, inputs, lengths)
        local output_lengths
        inputs, output_lengths = mask_padding(inputs, lengths)
        local activation = stem(inputs)
        local batch, time = unpack(activation:shape())
        local hidden = relu(activation:reshape({ batch * time, width }))
        local first_hidden = relu(first(hidden) + hidden)
        local second_hidden = relu(second(first_hidden) + first_hidden)
        local logits = classifier(second_hidden):reshape({ batch, time, classes })
        if observe then observe(output_lengths, activation, hidden, first_hidden, second_hidden, logits) end
        return logits, output_lengths
    end, nil, { stem, first, second, classifier })
end
