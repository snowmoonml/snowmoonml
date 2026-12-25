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

local base = sm.data.range(1, 8)
local source = sm.data.filter_map(base, {
    filter_id = "odd-v1", predicate = function(value) return value % 2 == 1 end,
    map_id = "double-v1", map = function(value) return value * 2 end,
})
assert(source:fingerprint() == "filter-map-v1:odd-v1:double-v1:range-v1:first=1:stop=8:step=1:count=7")
local values = drain(source)
assert(#values == 4 and values[1] == 2 and values[2] == 6 and values[3] == 10 and values[4] == 14)
local base2 = sm.data.range(1, 8)
local resumed_source = sm.data.filter_map(base2, {
    filter_id = "odd-v1", predicate = function(value) return value % 2 == 1 end,
    map_id = "double-v1", map = function(value) return value * 2 end,
})
local cursor = resumed_source:initial_cursor()
local first, next_cursor = resumed_source:read(cursor)
assert(first == 2)
local second, final_cursor = resumed_source:read(next_cursor)
assert(second == 6)
local stream = sm.data.stream(resumed_source, { batch_size = 2 })
local batch = stream()
assert(batch[1] == 2 and batch[2] == 6)
local next_batch = stream()
assert(next_batch[1] == 10 and next_batch[2] == 14 and stream() == nil)
check.fails("unknown filter_map source cursor field", function()
    resumed_source:read({ version = 1, source = cursor.source, extra = 1 })
end)
check.fails("must return a boolean", function()
    local bad = sm.data.filter_map(sm.data.range(1, 3), {
        filter_id = "bad", predicate = function() return 1 end,
        map_id = "map", map = function(value) return value end,
    })
    bad:read(bad:initial_cursor())
end)
check.fails("must return a non-nil value", function()
    local bad = sm.data.filter_map(sm.data.range(1, 3), {
        filter_id = "all", predicate = function() return true end,
        map_id = "nil", map = function() return nil end,
    })
    bad:read(bad:initial_cursor())
end)
check.fails("requires a map function", function()
    sm.data.filter_map(sm.data.range(1, 3), { filter_id = "a", predicate = function() return true end })
end)
resumed_source:close()
resumed_source:close()
check.fails("is closed", function() resumed_source:read(cursor) end)

local taken = sm.data.take(sm.data.range(1, 8), 3)
assert(taken:fingerprint() == "slice-v1:offset=0:limit=3:range-v1:first=1:stop=8:step=1:count=7")
local taken_values = drain(taken)
assert(#taken_values == 3 and taken_values[1] == 1 and taken_values[3] == 3)
assert(#drain(sm.data.take(sm.data.range(1, 5), 0)) == 0)
assert(#drain(sm.data.take(sm.data.range(1, 5), 10)) == 4)
assert(#drain(sm.data.limit(sm.data.range(1, 5), 2)) == 2)
check.fails("count must be a non-negative exact integer", function()
    sm.data.take(sm.data.range(1, 5), -1)
end)
local skipped = sm.data.skip(sm.data.range(1, 6), 2)
assert(skipped:fingerprint() == "slice-v1:offset=2:limit=all:range-v1:first=1:stop=6:step=1:count=5")
local skip_values = drain(skipped)
assert(#skip_values == 3 and skip_values[1] == 3 and skip_values[3] == 5)
assert(#drain(sm.data.skip(sm.data.range(1, 5), 10)) == 0)
check.fails("count must be a non-negative exact integer", function()
    sm.data.skip(sm.data.range(1, 5), -1)
end)
print("PASS filter_map/skip/take source behavior and validation")
