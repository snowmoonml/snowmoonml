-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local items = { "a", "b", "c", "d", "e", "f" }
local source = {}
function source:fingerprint() return "slice-fixture-v1" end
function source:initial_cursor() return { index = 0 } end
function source:validate_cursor(cursor)
    assert(type(cursor) == "table" and type(cursor.index) == "number"
        and cursor.index >= 0 and cursor.index <= #items and cursor.index % 1 == 0,
        "bad slice fixture cursor")
end
function source:read(cursor)
    local index = cursor.index + 1
    if index > #items then return nil end
    cursor.index = index
    return items[index], cursor
end

local function walk(sliced)
    local result, cursor = {}, sliced:initial_cursor()
    while true do
        local item, next_cursor = sliced:read(cursor)
        if item == nil then break end
        result[#result + 1] = item
        cursor = next_cursor
    end
    return table.concat(result, ",")
end

assert(walk(sm.data.slice(source)) == "a,b,c,d,e,f")
assert(walk(sm.data.slice(source, { offset = 2 })) == "c,d,e,f")
assert(walk(sm.data.slice(source, { limit = 3 })) == "a,b,c")
assert(walk(sm.data.slice(source, { offset = 2, limit = 3 })) == "c,d,e")
assert(walk(sm.data.slice(source, { offset = 10 })) == "")
assert(walk(sm.data.slice(source, { limit = 0 })) == "")
assert(sm.data.slice(source, { offset = 2, limit = 3 }):fingerprint()
    == "slice-v1:offset=2:limit=3:slice-fixture-v1")
assert(sm.data.slice(source):fingerprint() == "slice-v1:offset=0:limit=all:slice-fixture-v1")

local loader = sm.data.stream(sm.data.slice(source, { offset = 1, limit = 4 }), { batch_size = 2 })
local first = loader()
assert(table.concat(first, ",") == "b,c")
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.slice(source, { offset = 1, limit = 4 }), { batch_size = 2 })
    :load_state_dict(saved)
local second = resumed()
assert(table.concat(second, ",") == "d,e")
assert(resumed() == nil)
local wrong_offset = sm.data.stream(sm.data.slice(source, { offset = 2, limit = 4 }), { batch_size = 2 })
check.fails("stream dataset fingerprint mismatch", function() wrong_offset:load_state_dict(saved) end)
local wrong_limit = sm.data.stream(sm.data.slice(source, { offset = 1, limit = 5 }), { batch_size = 2 })
check.fails("stream dataset fingerprint mismatch", function() wrong_limit:load_state_dict(saved) end)

local direct = sm.data.slice(source, { offset = 2, limit = 2 })
local cursor = direct:initial_cursor()
local _, next_cursor = direct:read(cursor)
local invalid = { version = 1, source = next_cursor.source, skipped = 3, emitted = 1 }
check.fails("skipped exceeds offset", function() direct:validate_cursor(invalid) end)
invalid = { version = 1, source = { index = 1 }, skipped = 2, emitted = 3 }
check.fails("emitted exceeds limit", function() direct:validate_cursor(invalid) end)
invalid = { version = 1, source = { index = 1 }, skipped = 2, emitted = 1, extra = true }
check.fails("unknown slice source cursor field", function() direct:validate_cursor(invalid) end)
invalid = { version = 1, source = { index = 99 }, skipped = 2, emitted = 0 }
check.fails("bad slice fixture cursor", function() direct:validate_cursor(invalid) end)
check.fails("unknown slice source option", function() sm.data.slice(source, { start = 1 }) end)
check.fails("slice source offset", function() sm.data.slice(source, { offset = -1 }) end)
check.fails("slice source limit", function() sm.data.slice(source, { limit = 1.5 }) end)

local failing = {}
function failing:fingerprint() return "slice-fail-v1" end
function failing:initial_cursor() return 0 end
function failing:read(offset)
    if offset == 1 then error("slice read failed") end
    if offset >= #items then return nil end
    return items[offset + 1], offset + 1
end
local failing_loader = sm.data.stream(sm.data.slice(failing, { offset = 1 }), { batch_size = 1 })
check.fails("slice read failed", function() failing_loader:next() end)
assert(failing_loader:state_dict().position == 0)

local closed = 0
local closing = {}
function closing:fingerprint() return "slice-close-v1" end
function closing:initial_cursor() return 0 end
function closing:read() return nil end
function closing:close() closed = closed + 1 end
local sliced = sm.data.slice(closing, { limit = 1 })
sliced:close()
sliced:close()
assert(closed == 1)
check.fails("slice source is closed", function() sliced:read(sliced:initial_cursor()) end)

print("PASS sliced source offsets, limits, stream resume, cursor validation, errors, and close")
