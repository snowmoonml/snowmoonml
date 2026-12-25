-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local source = sm.data.range(1, 6)
local values = sm.data.collect(source)
assert(#values == 5 and values[1] == 1 and values[5] == 5)
source:close()
assert(sm.data.count(sm.data.range(1, 6)) == 5)
assert(sm.data.count(sm.data.range(1, 1)) == 0)
check.fails("collect source must implement", function() sm.data.collect({}) end)
check.fails("count source must implement", function() sm.data.count(nil) end)
print("PASS data.collect and data.count sinks, validation")

local first_source = sm.data.range(3, 7)
assert(sm.data.first(first_source) == 3)
first_source:close()
assert(sm.data.first(sm.data.range(1, 1)) == nil)
local visited = {}
local count = sm.data.each(sm.data.range(1, 5), function(value, index)
    visited[#visited + 1] = value + index
end)
assert(count == 4 and #visited == 4 and visited[1] == 2 and visited[4] == 8)
local total = sm.data.reduce(sm.data.range(1, 6), {
    initial = 0, reducer = function(accumulator, value, index) return accumulator + value * index end,
})
-- values 1,2,3,4,5 with indices 1..5 => 1+4+9+16+25 = 55
assert(total == 55)
check.fails("reduce source options must be a table", function()
    sm.data.reduce(sm.data.range(1, 3), "bad")
end)
check.fails("unknown reduce source option", function()
    sm.data.reduce(sm.data.range(1, 3), { reducer = function(a) return a end, bogus = true })
end)
check.fails("requires a reducer function", function()
    sm.data.reduce(sm.data.range(1, 3), { initial = 0 })
end)
check.fails("each visitor must be a function", function()
    sm.data.each(sm.data.range(1, 3), "bad")
end)
print("PASS data.first/each/reduce sinks and validation")
