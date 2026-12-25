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

local base = sm.data.range(1, 7)
local taken = sm.data.take_while(base, {
    take_id = "lt4", predicate = function(value) return value < 4 end,
})
assert(taken:fingerprint() == "take-while-v1:lt4:" .. base:fingerprint())
local prefix = drain(taken)
assert(#prefix == 3 and prefix[1] == 1 and prefix[2] == 2 and prefix[3] == 3)

local drop_base = sm.data.range(1, 7)
local dropped = sm.data.drop_while(drop_base, {
    drop_id = "lt4", predicate = function(value) return value < 4 end,
})
assert(dropped:fingerprint() == "drop-while-v1:lt4:" .. drop_base:fingerprint())
local suffix = drain(dropped)
assert(#suffix == 3 and suffix[1] == 4 and suffix[2] == 5 and suffix[3] == 6)

local source = sm.data.take_while(sm.data.range(1, 8), {
    take_id = "lt6", predicate = function(value) return value < 6 end,
})
local cursor = source:initial_cursor()
local first, after_first = source:read(cursor)
assert(first == 1)
local second, after_second = source:read(after_first)
assert(second == 2)
local rolled = source:read(after_first)
assert(rolled == second)
source:close()
source:close()
check.fails("is closed", function() source:read(after_second) end)

local drop_source = sm.data.drop_while(sm.data.range(1, 7), {
    drop_id = "lt3", predicate = function(value) return value < 3 end,
})
local drop_cursor = drop_source:initial_cursor()
local value, next_cursor = drop_source:read(drop_cursor)
assert(value == 3 and next_cursor.dropping == false)
local continued, final_cursor = drop_source:read(next_cursor)
assert(continued == 4 and final_cursor.dropping == false)
local replay, _ = drop_source:read(next_cursor)
assert(replay == continued)
drop_source:close()

check.fails("predicate must return a boolean", function()
    local bad = sm.data.take_while(sm.data.range(1, 3), {
        take_id = "bad", predicate = function() return 1 end,
    })
    bad:read(bad:initial_cursor())
end)
check.fails("requires a predicate function and a nonempty drop_id", function()
    sm.data.drop_while(sm.data.range(1, 3), { drop_id = "" })
end)
check.fails("unknown drop_while source cursor field", function()
    local valid = sm.data.drop_while(sm.data.range(1, 3), {
        drop_id = "ok", predicate = function() return true end,
    })
    valid:read({ version = 1, dropping = true, source = {}, extra = 1 })
end)
print("PASS take_while/drop_while wrappers, fingerprints, cursors, rollback, validation")
