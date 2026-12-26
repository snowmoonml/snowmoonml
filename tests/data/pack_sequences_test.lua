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

local sequences = {
    tensor({ 1, 2, 3 }, { 3 }), tensor({ 4, 5 }, { 2 }), tensor({}, { 0 }), tensor({ 6 }, { 1 }),
}
local packed = sm.data.pack_sequences(sequences, { length = 4, padding_value = -1 })
assert(packed:dtype() == "float32" and packed:device() == device)
check.tensor(packed:to("cpu"), { 2, 4 }, { 1, 2, 3, 4, 5, 6, -1, -1 })
local dropped = sm.data.pack_sequences(sequences, { length = 4, padding_value = -1, drop_last = true })
check.tensor(dropped:to("cpu"), { 1, 4 }, { 1, 2, 3, 4 })
local separated = sm.data.pack_sequences({ tensor({ 1, 2 }, { 2 }), tensor({ 3 }, { 1 }) }, {
    length = 4, separator = 0, padding_value = -1,
})
check.tensor(separated:to("cpu"), { 1, 4 }, { 1, 2, 0, 3 })
local multiline = sm.data.pack_sequences({ tensor({ 1, 2, 3 }, { 3 }), tensor({ 4 }, { 1 }) }, {
    length = 2, separator = 9,
})
check.tensor(multiline:to("cpu"), { 3, 2 }, { 1, 2, 3, 9, 4, 0 })
local exact = sm.data.pack_sequences({ tensor({ 1, 2 }, { 2 }), tensor({ 3, 4 }, { 2 }) }, {
    length = 2, separator = 9,
})
check.tensor(exact:to("cpu"), { 3, 2 }, { 1, 2, 9, 3, 4, 0 })
local all_empty = sm.data.pack_sequences({ tensor({}, { 0 }) }, { length = 3 })
assert(all_empty:shape()[1] == 0 and all_empty:shape()[2] == 3)
local bools = sm.data.pack_sequences({
    tensor({ true, false }, { 2 }, { dtype = "bool" }), tensor({ true }, { 1 }, { dtype = "bool" }),
}, { length = 2, separator = false, padding_value = false })
assert(bools:dtype() == "bool")
check.tensor(bools:to("cpu"), { 2, 2 }, { true, false, false, true })

do
    local packed_docs, packed_lengths, packed_mask, document_ids = sm.data.pack_sequences(sequences, {
        length = 4, padding_value = -1, return_lengths = true, return_mask = true, return_document_ids = true,
    })
    check.tensor(packed_docs:to("cpu"), { 2, 4 }, { 1, 2, 3, 4, 5, 6, -1, -1 })
    check.tensor(packed_lengths:to("cpu"), { 2 }, { 4, 2 })
    check.tensor(packed_mask:to("cpu"), { 2, 4 }, { true, true, true, true, true, true, false, false })
    assert(document_ids:dtype() == "int64" and document_ids:device() == device)
    check.tensor(document_ids:to("cpu"), { 2, 4 }, { 1, 1, 1, 2, 2, 3, 0, 0 })
    local _, dropped_docs = sm.data.pack_sequences(sequences, {
        length = 4, padding_value = -1, drop_last = true, return_document_ids = true,
    })
    check.tensor(dropped_docs:to("cpu"), { 1, 4 }, { 1, 1, 1, 2 })
    local _, separated_docs = sm.data.pack_sequences({
        tensor({ 1, 2 }, { 2 }), tensor({ 3 }, { 1 }),
    }, { length = 4, separator = 0, padding_value = -1, return_document_ids = true })
    check.tensor(separated_docs:to("cpu"), { 1, 4 }, { 1, 1, 1, 2 })
    local _, multiline_docs = sm.data.pack_sequences({
        tensor({ 1, 2, 3 }, { 3 }), tensor({ 4 }, { 1 }),
    }, { length = 2, separator = 9, return_document_ids = true })
    assert(multiline_docs:dtype() == "int64")
    check.tensor(multiline_docs:to("cpu"), { 3, 2 }, { 1, 1, 1, 1, 2, 0 })
    local ordered_pack, ordered_docs = sm.data.pack_sequences({ tensor({ 1 }, { 1 }) }, {
        length = 2, return_document_ids = true,
    })
    assert(ordered_docs ~= nil and ordered_docs:shape()[1] == 1 and ordered_docs:get(1, 2) == 0)
    assert(ordered_pack:get(1, 1) == 1)
    local _, ordered_lengths, ordered_mask, ordered_all_docs = sm.data.pack_sequences({
        tensor({ 1, 2 }, { 2 }), tensor({ 3 }, { 1 }),
    }, { length = 2, return_lengths = true, return_mask = true, return_document_ids = true })
    check.tensor(ordered_lengths:to("cpu"), { 2 }, { 2, 1 })
    check.tensor(ordered_mask:to("cpu"), { 2, 2 }, { true, true, true, false })
    check.tensor(ordered_all_docs:to("cpu"), { 2, 2 }, { 1, 1, 2, 0 })
    local _, bool_docs = sm.data.pack_sequences({
        tensor({ true, false }, { 2 }, { dtype = "bool" }), tensor({ true }, { 1 }, { dtype = "bool" }),
    }, { length = 2, separator = false, padding_value = false, return_document_ids = true })
    check.tensor(bool_docs:to("cpu"), { 2, 2 }, { 1, 1, 1, 2 })
    local empty_output, empty_ids = sm.data.pack_sequences({ tensor({}, { 0 }) }, {
        length = 3, return_document_ids = true,
    })
    assert(empty_output:shape()[1] == 0 and empty_output:shape()[2] == 3)
    assert(empty_ids:dtype() == "int64" and empty_ids:shape()[1] == 0 and empty_ids:shape()[2] == 3)
    local packed_all, lengths_pos, mask_pos, docs_pos, positions = sm.data.pack_sequences({
        tensor({ 1, 2 }, { 2 }), tensor({ 3 }, { 1 }), tensor({ 4, 5 }, { 2 }),
    }, { length = 4, separator = 9, padding_value = 0, return_lengths = true, return_mask = true,
        return_document_ids = true, return_position_ids = true })
    check.tensor(packed_all:to("cpu"), { 2, 4 }, { 1, 2, 9, 3, 9, 4, 5, 0 })
    check.tensor(lengths_pos:to("cpu"), { 2 }, { 4, 3 })
    check.tensor(mask_pos:to("cpu"), { 2, 4 }, { true, true, true, true, true, true, true, false })
    check.tensor(docs_pos:to("cpu"), { 2, 4 }, { 1, 1, 1, 2, 2, 3, 3, 0 })
    check.tensor(positions:to("cpu"), { 2, 4 }, { 1, 2, 3, 1, 2, 1, 2, 0 })
    assert(positions:dtype() == "int64" and positions:device() == device)
    local _, empty_positions = sm.data.pack_sequences({ tensor({}, { 0 }) }, {
        length = 3, return_position_ids = true,
    })
    assert(empty_positions:dtype() == "int64" and empty_positions:shape()[1] == 0 and empty_positions:shape()[2] == 3)
    local without_positions = sm.data.pack_sequences({ tensor({ 1 }, { 1 }) }, { length = 2 })
    assert(without_positions ~= nil)
end

check.fails("dense sequence array", function() sm.data.pack_sequences({ [2] = tensor({ 1 }, { 1 }) }) end)
check.fails("at least one sequence", function() sm.data.pack_sequences({}) end)
check.fails("expects tensors", function() sm.data.pack_sequences({ 1 }, { length = 2 }) end)
check.fails("1D sequences", function()
    sm.data.pack_sequences({ tensor({ 1, 2, 3, 4 }, { 2, 2 }) }, { length = 2 })
end)
check.fails("share dtype and device", function()
    sm.data.pack_sequences({ tensor({ 1 }, { 1 }), tensor({ 1 }, { 1 }, { dtype = "float64" }) }, { length = 2 })
end)
check.fails("length must be a positive", function() sm.data.pack_sequences(sequences, { length = 0 }) end)
check.fails("drop_last must be a boolean", function()
    sm.data.pack_sequences(sequences, { length = 2, drop_last = 1 })
end)
check.fails("return_document_ids must be a boolean", function()
    sm.data.pack_sequences(sequences, { length = 2, return_document_ids = 1 })
end)
check.fails("return_position_ids must be a boolean", function()
    sm.data.pack_sequences(sequences, { length = 2, return_position_ids = 1 })
end)
check.fails("unknown pack_sequences option", function()
    sm.data.pack_sequences(sequences, { length = 2, pad = 0 })
end)
print("PASS " .. device .. " pack_sequences packing, separators, drop_last, document/position IDs, dtypes, empties, and validation")
