-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local spec_augment = require("examples.asr.spec_augment")
local check = require("tests.check")

local settings = { time_masks = 1, freq_masks = 1, time_width = 2, freq_width = 2, seed = 10213 }
local function features()
    return sm.ones({ 2, 6, 4 })
end
local first = spec_augment.apply(features(), { 4, 0 }, 3, settings)
local second = spec_augment.apply(features(), { 4, 0 }, 3, settings)
assert((first - second):abs():max():get() == 0, "spec augment is not deterministic for a step")
assert(first:get(2, 1, 1) == 1 and first:get(2, 6, 4) == 1, "spec augment masked padding row")
assert(first:get(1, 5, 1) == 1 and first:get(1, 6, 1) == 1, "spec augment masked beyond utterance length")
local changed = spec_augment.apply(features(), { 4, 0 }, 4, settings)
assert((first - changed):abs():max():get() > 0, "spec augment ignored the step seed")
local disabled = spec_augment.apply(features(), { 4, 0 }, 3,
    { time_masks = 0, freq_masks = 0, time_width = 2, freq_width = 2, seed = 10213 })
assert(disabled:min():get() == 1 and disabled:max():get() == 1)
check.fails("spec augment time_width must be an exact integer >= 1", function()
    spec_augment.apply(features(), { 4, 0 }, 3,
        { time_masks = 1, freq_masks = 0, time_width = 0, freq_width = 2, seed = 1 })
end)
check.fails("spec augment expects one length per utterance", function()
    spec_augment.apply(features(), { 4 }, 3, settings)
end)
print("PASS ASR SpecAugment deterministic step masking, length bounds, disable path, and validation")
