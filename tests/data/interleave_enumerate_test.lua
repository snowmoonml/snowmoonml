-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function drain(source)
    local result, cursor = {}, source:initial_cursor()
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        result[#result + 1] = value
        cursor = next_cursor
    end
    source:close()
    return result
end

local interleaved = sm.data.interleave(sm.data.range(1, 4), sm.data.range(10, 12))
local values = drain(interleaved)
assert(#values == 5 and values[1] == 1 and values[2] == 10 and values[3] == 2
    and values[4] == 11 and values[5] == 3)
local probe = sm.data.interleave(sm.data.range(1, 3), sm.data.range(4, 6))
local cursor = probe:initial_cursor()
check.fails("one done flag per source", function()
    probe:read({ version = 1, index = 1, cursors = cursor.cursors, done = { false } })
end)
check.fails("unknown interleave source cursor field", function()
    probe:read({ version = 1, index = 1, cursors = cursor.cursors, done = cursor.done, extra = 1 })
end)
probe:close()
probe:close()
check.fails("interleave source is closed", function() probe:read(cursor) end)
check.fails("at least one source", function() sm.data.interleave({}) end)
local interleaved_stream = sm.data.stream(sm.data.interleave(sm.data.range(1, 4), sm.data.range(10, 12)),
    { batch_size = 2 })
local first = interleaved_stream()
assert(first[1] == 1 and first[2] == 10)

local enumerated = sm.data.enumerate(sm.data.range(5, 8))
assert(enumerated:fingerprint() == "enumerate-v1:range-v1:first=5:stop=8:step=1:count=3")
local items = drain(enumerated)
assert(#items == 3 and items[1].index == 1 and items[1].value == 5
    and items[3].index == 3 and items[3].value == 7)
local enum_probe = sm.data.enumerate(sm.data.range(1, 3))
local enum_cursor = enum_probe:initial_cursor()
enum_probe:read(enum_cursor)
check.fails("unknown enumerate source cursor field", function()
    local c = enum_probe:initial_cursor()
    enum_probe:read({ version = 1, index = 0, source = c.source, extra = 1 })
end)
check.fails("index must be a non-negative integer", function()
    local c = enum_probe:initial_cursor()
    enum_probe:read({ version = 1, index = -1, source = c.source })
end)
enum_probe:close()
enum_probe:close()
check.fails("enumerate source is closed", function() enum_probe:read(enum_cursor) end)
check.fails("must implement fingerprint", function() sm.data.enumerate({}) end)
print("PASS interleave/enumerate sources values, resume, validation, and close")
