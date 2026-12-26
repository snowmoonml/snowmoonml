-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function collect(source)
    local result, cursor = {}, source:initial_cursor()
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        result[#result + 1] = value
        cursor = next_cursor
    end
    return result
end

local base = sm.data.array({ "a", "b", "c", "d", "e" }, { fingerprint = "select-fixture-v1" })
local selected = sm.data.select(base, { indices = { 3, 1, 3, 5 } })
assert(selected:fingerprint() == "select-v1:indices=3,1,3,5:array-v1:select-fixture-v1")
local values = collect(selected)
assert(#values == 4 and values[1] == "c" and values[2] == "a" and values[3] == "c" and values[4] == "e")
selected:close()

local ascending = sm.data.select(sm.data.array({ 10, 20, 30, 40 }, { fingerprint = "asc-v1" }),
    { indices = { 1, 3, 4 } })
local stream = sm.data.stream(ascending, { batch_size = 2 })
local first = stream()
assert(#first == 2 and first[1] == 10 and first[2] == 30)
local saved = stream:state_dict()
local resumed = sm.data.stream(sm.data.select(sm.data.array({ 10, 20, 30, 40 }, { fingerprint = "asc-v1" }),
    { indices = { 1, 3, 4 } }), { batch_size = 2 }):load_state_dict(saved)
local rest = resumed()
assert(#rest == 1 and rest[1] == 40 and resumed() == nil)
check.fails("stream dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.select(sm.data.array({ 10, 20, 30, 40 }, { fingerprint = "wrong-v1" }),
        { indices = { 1, 3, 4 } }), { batch_size = 2 }):load_state_dict(saved)
end)

local empty = sm.data.select(sm.data.array({ "a", "b" }, { fingerprint = "empty-v1" }), { indices = {} })
assert(#collect(empty) == 0)
empty:close()
check.fails("exceeds source length", function()
    collect(sm.data.select(sm.data.array({ "a", "b" }, { fingerprint = "bounds-v1" }), { indices = { 2, 9 } }))
end)
check.fails("source is closed", function()
    local source = sm.data.select(sm.data.array({ "a" }, { fingerprint = "closed-v1" }), { indices = { 1 } })
    source:close()
    source:initial_cursor()
end)
check.fails("unknown select source option", function()
    sm.data.select(sm.data.array({ "a" }, { fingerprint = "opt-v1" }), { indices = { 1 }, extra = true })
end)
check.fails("dense integer array", function()
    sm.data.select(sm.data.array({ "a" }, { fingerprint = "dense-v1" }), { indices = { [2] = 1 } })
end)
check.fails("indices[1] must be an exact integer >= 1", function()
    sm.data.select(sm.data.array({ "a" }, { fingerprint = "zero-v1" }), { indices = { 0 } })
end)
check.fails("indices[1] must be an exact integer >= 1", function()
    sm.data.select(sm.data.array({ "a" }, { fingerprint = "float-v1" }), { indices = { 1.5 } })
end)
local bad_cursor = sm.data.select(sm.data.array({ "a" }, { fingerprint = "cursor-v1" }), { indices = { 1 } })
check.fails("select source cursor next_index exceeds selection", function()
    bad_cursor:validate_cursor({ version = 1, next_index = 3, source = 0, source_position = 1 })
end)
print("PASS select source ordering, duplicates, empty selection, bounds, checkpoint resume, fingerprint, and validation")
