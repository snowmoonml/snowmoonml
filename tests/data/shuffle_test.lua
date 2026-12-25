-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local items = { "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa" }
local reads, closed = 0, 0
local source = {}
function source:fingerprint() return "shuffle-fixture-v1" end
function source:initial_cursor() return { index = 0 } end
function source:validate_cursor(cursor)
    assert(type(cursor) == "table" and type(cursor.index) == "number"
        and cursor.index >= 0 and cursor.index <= #items and cursor.index % 1 == 0,
        "bad shuffle fixture cursor")
end
function source:read(cursor)
    reads = reads + 1
    local index = cursor.index + 1
    if index > #items then return nil end
    cursor.index = index
    return { id = index, value = items[index] }, cursor
end
function source:close() closed = closed + 1 end

local function walk(shuffled)
    local result = {}
    local cursor = shuffled:initial_cursor()
    while true do
        local item, next_cursor = shuffled:read(cursor)
        if item == nil then break end
        result[#result + 1] = item.value
        cursor = next_cursor
    end
    return result
end

local a = walk(sm.data.shuffle(source, { capacity = 4, seed = 42 }))
local b = walk(sm.data.shuffle(source, { capacity = 4, seed = 42 }))
assert(#a == #items)
assert(table.concat(a, ",") == table.concat(b, ","), "shuffle is not deterministic")
local seen = {}
for _, value in ipairs(a) do
    assert(not seen[value], "shuffle emitted a duplicate record")
    seen[value] = true
end
for _, value in ipairs(items) do assert(seen[value], "shuffle dropped record " .. value) end
local capacity_one = walk(sm.data.shuffle(source, { capacity = 1, seed = 42 }))
assert(table.concat(capacity_one, ",") == table.concat(items, ","), "capacity one shuffle must preserve order")
assert(sm.data.shuffle(source):fingerprint() == "shuffle-v1:capacity=1024:seed=1:shuffle-fixture-v1")

local shuffled_options = { capacity = 3, seed = 17 }
local loader = sm.data.stream(sm.data.shuffle(source, shuffled_options), { batch_size = 2 })
local full = {}
while true do
    local batch = loader()
    if batch == nil then break end
    for _, record in ipairs(batch) do full[#full + 1] = record.value end
end
assert(#full == #items)

local saved_loader = sm.data.stream(sm.data.shuffle(source, shuffled_options), { batch_size = 2 })
local prefix = {}
for _ = 1, 2 do
    local batch = saved_loader()
    for _, record in ipairs(batch) do prefix[#prefix + 1] = record.value end
end
local saved = saved_loader:state_dict()
local resumed = sm.data.stream(sm.data.shuffle(source, shuffled_options), { batch_size = 2 }):load_state_dict(saved)
local suffix = {}
while true do
    local batch = resumed()
    if batch == nil then break end
    for _, record in ipairs(batch) do suffix[#suffix + 1] = record.value end
end
-- Compare with a fresh full walk using the same stream options/cursor path.
local expected = {}
local fresh = sm.data.stream(sm.data.shuffle(source, shuffled_options), { batch_size = 2 })
while true do
    local batch = fresh()
    if batch == nil then break end
    for _, record in ipairs(batch) do expected[#expected + 1] = record.value end
end
local combined = {}
for _, value in ipairs(prefix) do combined[#combined + 1] = value end
for _, value in ipairs(suffix) do combined[#combined + 1] = value end
assert(table.concat(combined, ",") == table.concat(expected, ","), "shuffled stream resume diverged")

local wrong_seed = sm.data.stream(sm.data.shuffle(source, { capacity = 3, seed = 18 }), { batch_size = 2 })
check.fails("stream dataset fingerprint mismatch", function() wrong_seed:load_state_dict(saved) end)
local wrong_capacity = sm.data.stream(sm.data.shuffle(source, { capacity = 4, seed = 17 }), { batch_size = 2 })
check.fails("stream dataset fingerprint mismatch", function() wrong_capacity:load_state_dict(saved) end)

local direct = sm.data.shuffle(source, shuffled_options)
local direct_cursor = direct:initial_cursor()
local _, next_cursor = direct:read(direct_cursor)
local invalid = { version = 1, source_cursor = next_cursor.source_cursor, buffer = {}, exhausted = false,
    state = 0 }
check.fails("invalid shuffle source cursor state", function() direct:validate_cursor(invalid) end)
invalid = { version = 1, source_cursor = next_cursor.source_cursor,
    buffer = { "a", "b", "c", "d" }, exhausted = false, state = 1 }
check.fails("buffer exceeds capacity", function() direct:validate_cursor(invalid) end)
invalid = { version = 1, source_cursor = { index = 99 }, buffer = {}, exhausted = false, state = 1 }
check.fails("bad shuffle fixture cursor", function() direct:validate_cursor(invalid) end)
check.fails("unknown shuffle source option", function()
    sm.data.shuffle(source, { capacity = 2, seed = 1, maps = {} })
end)
check.fails("shuffle source capacity", function() sm.data.shuffle(source, { capacity = 0, seed = 1 }) end)
check.fails("shuffle source seed", function() sm.data.shuffle(source, { capacity = 2, seed = 0 }) end)

local failing = {}
function failing:fingerprint() return "shuffle-fail-v1" end
function failing:initial_cursor() return 0 end
function failing:read(offset)
    if offset == 2 then error("shuffle read failed") end
    if offset >= #items then return nil end
    return items[offset + 1], offset + 1
end
local failing_loader = sm.data.stream(sm.data.shuffle(failing, { capacity = 2, seed = 5 }), { batch_size = 1 })
local first = failing_loader()
assert(first[1] == items[1] or first[1] == items[2])
check.fails("shuffle read failed", function() failing_loader:next() end)
assert(failing_loader:state_dict().position == 1)

local empty_source = {}
function empty_source:fingerprint() return "shuffle-empty-v1" end
function empty_source:initial_cursor() return 0 end
function empty_source:read() return nil end
assert(sm.data.stream(sm.data.shuffle(empty_source, { capacity = 2, seed = 1 }))() == nil)

local closing_source = {}
function closing_source:fingerprint() return "shuffle-close-v1" end
function closing_source:initial_cursor() return 0 end
function closing_source:read() return nil end
function closing_source:close() closed = closed + 1 end
local closed_shuffle = sm.data.shuffle(closing_source, { capacity = 2, seed = 1 })
closed_shuffle:close()
closed_shuffle:close()
assert(closed == 1 and closing_source._closed == nil)
check.fails("shuffle source is closed", function() closed_shuffle:read({}) end)

print("PASS shuffled source buffer, deterministic replay, stream checkpoint resume, validation, and errors")
