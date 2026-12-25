-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequences = { sm.tensor({ 1, 2, 3 }, { 3 }), sm.tensor({ 4 }, { 1 }) }
local padded = sm.data.pad_sequence(sequences, { pad_to_multiple_of = 4 })
assert(padded:shape()[1] == 2 and padded:shape()[2] == 4)
check.tensor(padded, { 2, 4 }, { 1, 2, 3, 0, 4, 0, 0, 0 }, 0)
local left = sm.data.pad_sequence(sequences, { pad_to_multiple_of = 2, padding_side = "left", return_mask = true })
assert(left:shape()[1] == 2 and left:shape()[2] == 4)
check.tensor(left:cast("float32"), { 2, 4 }, { 0, 1, 2, 3, 0, 0, 0, 4 }, 0)
local _, mask = sm.data.pad_sequence(sequences, { pad_to_multiple_of = 4, return_mask = true })
check.tensor(mask:cast("float32"), { 2, 4 }, { 1, 1, 1, 0, 1, 0, 0, 0 }, 0)
assert(sm.data.pad_sequence(sequences, { pad_to_multiple_of = 2 }):shape()[2] == 4)
check.fails("pad_to_multiple_of must be a positive exact integer", function()
    sm.data.pad_sequence(sequences, { pad_to_multiple_of = 0 })
end)
print("PASS pad_sequence pad_to_multiple_of with mask and validation")
