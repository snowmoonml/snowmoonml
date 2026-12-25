-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local records = { "a", "bb", "ccc", "dddd" }
local source, closed = {}, 0
function source:fingerprint() return "map-fixture-v1" end
function source:initial_cursor() return { index = 0 } end
function source:validate_cursor(cursor)
    assert(type(cursor) == "table" and type(cursor.index) == "number"
        and cursor.index >= 0 and cursor.index <= #records and cursor.index % 1 == 0,
        "bad map fixture cursor")
end
function source:read(cursor)
    local index = cursor.index + 1
    if index > #records then return nil end
    cursor.index = index
    return records[index], cursor
end
function source:close() closed = closed + 1 end

local mapped = sm.data.map(source, { map_id = "length-v1", map = function(value)
    return { text = value, length = #value }
end })
assert(mapped:fingerprint() == "map-v1:length-v1:map-fixture-v1")
local cursor, output = mapped:initial_cursor(), {}
while true do
    local value, next_cursor = mapped:read(cursor)
    if value == nil then break end
    output[#output + 1] = value
    cursor = next_cursor
end
assert(#output == #records)
for index, value in ipairs(output) do
    assert(value.text == records[index] and value.length == index)
end

local loader_options = { batch_size = 2, collate_id = "map-join-v1",
    collate = function(batch) local result = {} for i, item in ipairs(batch) do result[i] = item.length end return result end }
local loader = sm.data.stream(mapped, loader_options)
local first = loader()
assert(first[1] == 1 and first[2] == 2)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.map(source, { map_id = "length-v1", map = function(value)
    return { text = value, length = #value }
end }), loader_options):load_state_dict(saved)
local second = resumed()
assert(second[1] == 3 and second[2] == 4 and resumed() == nil)
check.fails("stream dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.map(source, { map_id = "other-v1", map = function(value) return value end }),
        loader_options):load_state_dict(saved)
end)

local error_source = {}
function error_source:fingerprint() return "map-error-v1" end
function error_source:initial_cursor() return 0 end
function error_source:read(offset)
    if offset >= #records then return nil end
    return records[offset + 1], offset + 1
end
local failing = sm.data.map(error_source, { map_id = "fail-v1", map = function(value)
    if value == "bb" then error("map transform failed") end
    return value
end })
local failing_loader = sm.data.stream(failing, { batch_size = 1 })
assert(failing_loader() ~= nil)
assert(failing_loader:state_dict().position == 1)
check.fails("map transform failed", function() failing_loader:next() end)
assert(failing_loader:state_dict().position == 1)
local nil_mapped = sm.data.map(error_source, { map_id = "nil-v1", map = function() return nil end })
check.fails("non-nil record", function()
    nil_mapped:read({ version = 1, source = 0 })
end)

check.fails("unknown map source option", function()
    sm.data.map(source, { map_id = "x", map = function(v) return v end, extra = true })
end)
check.fails("nonempty map_id", function()
    sm.data.map(source, { map_id = "", map = function(v) return v end })
end)
check.fails("requires a function", function()
    sm.data.map(source, { map_id = "x" })
end)
check.fails("unknown map source cursor field", function()
    mapped:validate_cursor({ version = 1, source = { index = 0 }, extra = true })
end)
check.fails("bad map fixture cursor", function()
    mapped:validate_cursor({ version = 1, source = { index = 99 } })
end)

mapped:close()
mapped:close()
assert(closed == 1)
check.fails("map source is closed", function() mapped:read({ version = 1, source = { index = 0 } }) end)

local empty = {}
function empty:fingerprint() return "map-empty-v1" end
function empty:initial_cursor() return 0 end
function empty:read() return nil end
assert(sm.data.stream(sm.data.map(empty, { map_id = "empty", map = function(v) return v end }))() == nil)

print("PASS mapped source transform, stream resume, validation, errors, and close")
