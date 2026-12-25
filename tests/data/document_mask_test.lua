-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.packed_documents")

local device = arg[1] or "cpu"
local options = { device = device }

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end

for _, case in ipairs(fixture.mask_cases) do
    local ids = tensor(case.ids, case.ids_shape, case.dtype)
    local mask
    if case.causal then
        mask = sm.data.document_mask(ids)
    else
        mask = sm.data.document_mask(ids, { causal = false })
    end
    assert(mask:dtype() == "float32" and mask:device() == device)
    check.tensor(mask:to("cpu"), case.expected_shape, case.expected)
end

do
    local ids = tensor({ 2, 2, 1, 1, 2 }, { 1, 5 }, "int32")
    local mask = sm.data.document_mask(ids)
    check.tensor(mask:to("cpu"), { 1, 5, 5 }, {
        0, 1, 1, 1, 1,
        0, 0, 1, 1, 1,
        1, 1, 0, 1, 1,
        1, 1, 0, 0, 1,
        0, 0, 1, 1, 0,
    })
    local transposed = tensor({ 1, 3, 1, 3, 2, 3, 0, 3 }, { 4, 2 }, "int32"):transpose(1, 2)
    local transposed_mask = sm.data.document_mask(transposed)
    check.tensor(transposed_mask:to("cpu"), { 2, 4, 4 }, {
        0, 1, 1, 1,
        0, 0, 1, 1,
        1, 1, 0, 1,
        1, 1, 1, 1,
        0, 1, 1, 1,
        0, 0, 1, 1,
        0, 0, 0, 1,
        0, 0, 0, 0,
    })
end

do
    local docs = sm.tensor({ 1, 2, 3 }, { 3 })
    local packed, lengths, valid, document_ids = sm.data.pack_sequences({
        docs, sm.tensor({ 4, 5, 6 }, { 3 }),
    }, {
        length = 8, separator = 9, return_lengths = true, return_mask = true, return_document_ids = true,
    })
    check.tensor(packed:to("cpu"), { 1, 8 }, { 1, 2, 3, 9, 4, 5, 6, 0 })
    check.tensor(lengths:to("cpu"), { 1 }, { 7 })
    check.tensor(valid:to("cpu"), { 1, 8 }, { true, true, true, true, true, true, true, false })
    check.tensor(document_ids:to("cpu"), { 1, 8 }, { 1, 1, 1, 1, 2, 2, 2, 0 })
    local mask = sm.data.document_mask(document_ids)
    check.tensor(mask:to("cpu"), { 1, 8, 8 }, {
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 1, 1, 1, 1,
        1, 1, 1, 1, 0, 1, 1, 1,
        1, 1, 1, 1, 0, 0, 1, 1,
        1, 1, 1, 1, 0, 0, 0, 1,
        1, 1, 1, 1, 1, 1, 1, 1,
    })
    local empty_ids = sm.tensor({}, { 2, 0 }, { device = device, dtype = "int64" })
    local empty_mask = sm.data.document_mask(empty_ids)
    assert(empty_mask:shape()[1] == 2 and empty_mask:shape()[2] == 0 and empty_mask:shape()[3] == 0)
end

check.fails("document_mask options must be a table", function()
    sm.data.document_mask(tensor({ 1 }, { 1 }, "int64"), "causal")
end)
check.fails("unknown document_mask option", function()
    sm.data.document_mask(tensor({ 1 }, { 1 }, "int64"), { pad = true })
end)
check.fails("document_mask causal must be a boolean", function()
    sm.data.document_mask(tensor({ 1 }, { 1 }, "int64"), { causal = 1 })
end)
check.fails("document_mask document_ids must be an int32 or int64 tensor", function()
    sm.data.document_mask(sm.tensor({ 1, 1 }, { 2 }, options))
end)
check.fails("document_mask document_ids must be an int32 or int64 tensor", function()
    sm.data.document_mask(sm.tensor({ true, true }, { 2 }, { device = device, dtype = "bool" }))
end)
check.fails("document_mask document_ids must be a 1D or 2D tensor", function()
    sm.data.document_mask(sm.tensor({ 1 }, {}, { device = device, dtype = "int64" }), { causal = true })
end)
check.fails("document_mask document_ids must be a 1D or 2D tensor", function()
    sm.data.document_mask(sm.tensor({ 1, 1, 1 }, { 1, 1, 3 }, { device = device, dtype = "int64" }))
end)
check.fails("document_mask expects an integer document_ids tensor", function()
    sm.data.document_mask({ 1, 1 })
end)
check.fails("non-negative exact integers", function()
    sm.data.document_mask(tensor({ 1, -1 }, { 2 }, "int64"))
end)
check.fails("building a document mask is unavailable inside sm.jit", function()
    sm.jit(function(ids) return sm.data.document_mask(ids) end)(tensor({ 1, 1 }, { 2 }, "int64"))
end)
check.fails("building a document mask is unavailable in a remat region", function()
    sm.remat(function(ids) return sm.data.document_mask(ids) end)(tensor({ 1, 1 }, { 2 }, "int64"))
end)
print("PASS " .. device .. " document_mask fixture, packing integration, validation, and JIT/remat limits")
