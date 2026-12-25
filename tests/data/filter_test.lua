-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = { 1, 2, 3, 4, 5, 6 }
local source, closed = {}, 0
function source:fingerprint() return "filter-fixture-v1" end
function source:initial_cursor() return { index = 0 } end
function source:validate_cursor(cursor)
    assert(type(cursor) == "table" and type(cursor.index) == "number"
        and cursor.index >= 0 and cursor.index <= #values and cursor.index % 1 == 0,
        "bad filter fixture cursor")
end
function source:read(cursor)
    local index = cursor.index + 1
    if index > #values then return nil end
    cursor.index = index
    return values[index], cursor
end
function source:close() closed = closed + 1 end

local filtered = sm.data.filter(source, { filter_id = "even-v1", predicate = function(value)
    return value % 2 == 0
end })
assert(filtered:fingerprint() == "filter-v1:even-v1:filter-fixture-v1")
local cursor, output = filtered:initial_cursor(), {}
while true do
    local value, next_cursor = filtered:read(cursor)
    if value == nil then break end
    output[#output + 1] = value
    cursor = next_cursor
end
assert(table.concat(output, ",") == "2,4,6")

local loader = sm.data.stream(filtered, { batch_size = 2 })
local first = loader()
assert(first[1] == 2 and first[2] == 4)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.filter(source, { filter_id = "even-v1", predicate = function(value)
    return value % 2 == 0
end }), { batch_size = 2 }):load_state_dict(saved)
local second = resumed()
assert(second[1] == 6 and resumed() == nil)
check.fails("stream dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.filter(source, { filter_id = "odd-v1", predicate = function(value)
        return value % 2 == 1
    end }), { batch_size = 2 }):load_state_dict(saved)
end)

local failing_source = {}
function failing_source:fingerprint() return "filter-error-v1" end
function failing_source:initial_cursor() return 0 end
function failing_source:read(offset)
    if offset >= #values then return nil end
    return values[offset + 1], offset + 1
end
local bad_predicate = sm.data.filter(failing_source, { filter_id = "bad-v1", predicate = function()
    return "yes"
end })
check.fails("predicate must return a boolean", function()
    bad_predicate:read({ version = 1, source = 0 })
end)
local throwing = sm.data.filter(failing_source, { filter_id = "throw-v1", predicate = function(value)
    if value == 3 then error("filter failed") end
    return true
end })
local throwing_loader = sm.data.stream(throwing, { batch_size = 1 })
local first_throw, second_throw = throwing_loader(), throwing_loader()
assert(first_throw[1] == 1 and second_throw[1] == 2)
check.fails("filter failed", function() throwing_loader:next() end)
assert(throwing_loader:state_dict().position == 2)

check.fails("unknown filter source option", function()
    sm.data.filter(source, { filter_id = "x", predicate = function() return true end, extra = true })
end)
check.fails("nonempty filter_id", function() sm.data.filter(source, { filter_id = "", predicate = function() return true end }) end)
check.fails("predicate function", function() sm.data.filter(source, { filter_id = "x" }) end)
check.fails("unknown filter source cursor field", function()
    filtered:validate_cursor({ version = 1, source = { index = 0 }, extra = true })
end)
check.fails("bad filter fixture cursor", function()
    filtered:validate_cursor({ version = 1, source = { index = 99 } })
end)
filtered:close()
filtered:close()
assert(closed == 1)
check.fails("filter source is closed", function() filtered:read({ version = 1, source = { index = 0 } }) end)

local empty = {}
function empty:fingerprint() return "filter-empty-v1" end
function empty:initial_cursor() return 0 end
function empty:read() return nil end
assert(sm.data.stream(sm.data.filter(empty, { filter_id = "empty", predicate = function() return true end }))() == nil)

print("PASS filtered source predicate, stream resume, validation, errors, and close")
