-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = { "a", "b", "c", "d" }
local source = sm.data.array(values, { fingerprint = "array-fixture-v1" })
assert(source:fingerprint() == "array-v1:array-fixture-v1")
assert(source:initial_cursor() == 0)
values[1] = "mutated"
assert(source:read(0) == "a")
local cursor, output = source:initial_cursor(), {}
while true do
    local item, next_cursor = source:read(cursor)
    if item == nil then break end
    output[#output + 1] = item
    cursor = next_cursor
end
assert(table.concat(output, ",") == "a,b,c,d")

local loader_options = { batch_size = 2, collate_id = "array-join-v1",
    collate = function(batch) return table.concat(batch, ",") end }
local loader = sm.data.stream(source, loader_options)
assert(loader() == "a,b")
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.array({ "a", "b", "c", "d" }, { fingerprint = "array-fixture-v1" }),
    loader_options):load_state_dict(saved)
assert(resumed() == "c,d" and resumed() == nil)
check.fails("stream dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.array({ "a", "b", "c", "d" }, { fingerprint = "other" }), loader_options)
        :load_state_dict(saved)
end)

check.fails("invalid array source cursor", function() source:read(-1) end)
check.fails("invalid array source cursor", function() source:read(5) end)
check.fails("invalid array source cursor", function() source:read(1.5) end)
check.fails("array source expects a dense array", function() sm.data.array({ [1] = "a", [3] = "c" }, { fingerprint = "x" }) end)
check.fails("array source expects a dense array", function() sm.data.array({ a = 1 }, { fingerprint = "x" }) end)
local automatic = sm.data.array({ 1, "two", { 3, true } }, {})
assert(automatic:fingerprint():find("^array%-v1:auto%-") ~= nil)
local automatic_other = sm.data.array({ 1, "two", { 3, false } }, {})
assert(automatic:fingerprint() ~= automatic_other:fingerprint())
check.fails("automatic fingerprint requires plain data", function()
    sm.data.array({ sm.tensor({ 1 }) }, {})
end)
check.fails("fingerprint must be a nonempty string", function() sm.data.array(values, { fingerprint = "" }) end)
check.fails("unknown array source option", function()
    sm.data.array(values, { fingerprint = "x", extra = true })
end)
local empty = sm.data.array({}, { fingerprint = "empty-v1" })
assert(empty:read(0) == nil)
assert(sm.data.stream(empty)() == nil)
source:close()
source:close()
check.fails("array source is closed", function() source:read(0) end)
check.fails("array source is closed", function() source:fingerprint() end)

print("PASS array source values, copy isolation, stream resume, validation, and close")
