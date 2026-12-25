-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function tensor(values, shape, extra)
    local merged = { device = device }
    for key, value in pairs(extra or {}) do merged[key] = value end
    return sm.tensor(values, shape, merged)
end

local padded = sm.data.pad_sequence({
    tensor({ 1, 2, 3 }, { 3 }), tensor({ 4 }, { 1 }), tensor({}, { 0 }), tensor({ 5, 6 }, { 2 }),
}, { padding_value = -1 })
assert(padded:dtype() == "float32" and padded:device() == device)
check.tensor(padded:to("cpu"), { 4, 3 }, {
    1, 2, 3, 4, -1, -1, -1, -1, -1, 5, 6, -1,
})

local matrix = sm.data.pad_sequence({
    tensor({ 1, 2, 3, 4 }, { 2, 2 }), tensor({ 5, 6 }, { 1, 2 }),
}, { padding_value = 0 })
check.tensor(matrix:to("cpu"), { 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 0, 0 })

local labels = sm.data.pad_sequence({
    tensor({ true, false }, { 2 }, { dtype = "bool" }),
    tensor({ true }, { 1 }, { dtype = "bool" }),
}, { padding_value = false })
assert(labels:dtype() == "bool")
check.tensor(labels:to("cpu"), { 2, 2 }, { true, false, true, false })

local integers = sm.data.pad_sequence({
    sm.indices({ 1, 2 }, { 2 }, options), sm.indices({ 3 }, { 1 }, options),
}, { padding_value = 0 })
assert(integers:dtype() == "int64" or integers:dtype() == "int32")
check.tensor(integers:to("cpu"), { 2, 2 }, { 1, 2, 3, 0 })

local empty = sm.data.pad_sequence({ tensor({}, { 0, 2 }) }, { padding_value = 1 })
assert(empty:shape()[1] == 1 and empty:shape()[2] == 0 and empty:shape()[3] == 2)

-- Stream collation can use a deterministic padding recipe.
local records = { tensor({ 1, 2, 3 }, { 3 }), tensor({ 4 }, { 1 }) }
local collated = sm.data.pad_sequence(records, { padding_value = 0 })
check.tensor(collated:to("cpu"), { 2, 3 }, { 1, 2, 3, 4, 0, 0 })

check.fails("dense sequence array", function() sm.data.pad_sequence({ [2] = tensor({ 1 }, { 1 }) }) end)
check.fails("at least one sequence", function() sm.data.pad_sequence({}) end)
check.fails("expects tensors", function() sm.data.pad_sequence({ 1, 2 }) end)
check.fails("at least one dimension", function()
    sm.data.pad_sequence({ tensor({ 1 }, {}) })
end)
check.fails("sequence ranks must match", function()
    sm.data.pad_sequence({ tensor({ 1, 2 }, { 2 }), tensor({ 1, 2 }, { 1, 2 }) })
end)
check.fails("trailing dimensions must match", function()
    sm.data.pad_sequence({ tensor({ 1, 2, 3, 4 }, { 2, 2 }), tensor({ 1, 2, 3 }, { 1, 3 }) })
end)
check.fails("share dtype and device", function()
    sm.data.pad_sequence({ tensor({ 1 }, { 1 }), tensor({ 1 }, { 1 }, { dtype = "float64" }) })
end)
check.fails("unknown pad_sequence option", function()
    sm.data.pad_sequence({ tensor({ 1 }, { 1 }) }, { pad = 0 })
end)
print("PASS " .. device .. " pad_sequence shapes, padding values, dtypes, empty sequences, and validation")
