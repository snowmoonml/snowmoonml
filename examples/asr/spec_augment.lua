-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

local spec_augment = {}

local function integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value <= 2^53 and value % 1 == 0
        and value >= minimum, label .. " must be an exact integer >= " .. minimum)
    return value
end

function spec_augment.apply(features, lengths, step, settings)
    integer(settings.time_masks, "spec augment time_masks", 0)
    integer(settings.freq_masks, "spec augment freq_masks", 0)
    integer(settings.time_width, "spec augment time_width", 1)
    integer(settings.freq_width, "spec augment freq_width", 1)
    integer(settings.seed, "spec augment seed", 0)
    integer(step, "spec augment step", 0)
    if settings.time_masks == 0 and settings.freq_masks == 0 then return features end
    local tensor = require("snowmoon.core.tensor")
    local input = assert(tensor.state(features), "spec augment expects a feature tensor")
    assert(#input.shape == 3, "spec augment expects {batch, time, bands} features")
    local batch, time, bands = unpack(input.shape)
    assert(type(lengths) == "table" and #lengths == batch, "spec augment expects one length per utterance")
    for row = 1, batch do
        assert(type(lengths[row]) == "number" and lengths[row] >= 0 and lengths[row] <= time
            and lengths[row] % 1 == 0, "invalid spec augment utterance length")
    end
    local random = settings.seed % 2147483647
    if random == 0 then random = 1 end
    for _ = 1, step % 1000000 do random = (random * 16807) % 2147483647 end
    local function draw(limit)
        random = (random * 16807) % 2147483647
        return math.floor(random / 2147483647 * limit) + 1
    end
    sm.no_grad(function()
        for row = 1, batch do
            local length = lengths[row]
            if length > 0 then
                for _ = 1, settings.time_masks do
                    local span = draw(math.min(settings.time_width, length))
                    local start = draw(length - span + 1)
                    features:slice(1, row, row):slice(2, start, start + span - 1):fill_(0)
                end
                for _ = 1, settings.freq_masks do
                    local span = draw(math.min(settings.freq_width, bands))
                    local start = draw(bands - span + 1)
                    features:slice(1, row, row):slice(3, start, start + span - 1):fill_(0)
                end
            end
        end
    end)
    return features
end

return spec_augment
