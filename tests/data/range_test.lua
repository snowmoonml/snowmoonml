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

local ascending = sm.data.range(1, 6, 2)
assert(ascending:fingerprint() == "range-v1:first=1:stop=6:step=2:count=3")
local values = drain(ascending)
assert(#values == 3 and values[1] == 1 and values[2] == 3 and values[3] == 5)
local descending = drain(sm.data.range(5, 0, -2))
assert(#descending == 3 and descending[1] == 5 and descending[2] == 3 and descending[3] == 1)
assert(#drain(sm.data.range(1, 1, 1)) == 0)
assert(#drain(sm.data.range(1, 0, 1)) == 0)
assert(#drain(sm.data.range(0, 1, -1)) == 0)
assert(#drain(sm.data.range(0, 1)) == 1)

local loader = sm.data.stream(sm.data.range(10, 16), { batch_size = 2 })
local first = loader()
assert(first[1] == 10 and first[2] == 11)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.range(10, 16), { batch_size = 2 }):load_state_dict(saved)
local second = resumed()
assert(second[1] == 12 and second[2] == 13)
local third = resumed()
assert(third[1] == 14 and resumed() == nil)
check.fails("stream dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.range(10, 17), { batch_size = 2 }):load_state_dict(saved)
end)
check.fails("invalid range source cursor", function() sm.data.range(0, 3):read(4) end)
check.fails("invalid range source cursor", function() sm.data.range(0, 3):read(-1) end)
check.fails("invalid range source cursor", function() sm.data.range(0, 3):read(1.5) end)
check.fails("first must be finite", function() sm.data.range(0 / 0, 3) end)
check.fails("stop must be finite", function() sm.data.range(0, math.huge) end)
check.fails("step must be nonzero", function() sm.data.range(0, 3, 0) end)
local empty = sm.data.range(0, 0)
assert(empty:read(0) == nil)
empty:close()
empty:close()
check.fails("range source is closed", function() empty:read(0) end)
check.fails("range source is closed", function() empty:fingerprint() end)

print("PASS numeric range source values, bounds, stream resume, validation, and close")
