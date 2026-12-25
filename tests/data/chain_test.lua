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

local source = sm.data.chain(sm.data.range(1, 4), sm.data.range(10, 13))
assert(source:fingerprint() == "chain-v1:2:range-v1:first=1:stop=4:step=1:count=3|range-v1:first=10:stop=13:step=1:count=3")
local values = drain(source)
assert(#values == 6 and values[1] == 1 and values[3] == 3 and values[4] == 10 and values[6] == 12)
local table_source = sm.data.chain({ sm.data.range(1, 2), sm.data.range(5, 6) })
assert(#drain(table_source) == 2 and drain(sm.data.chain(sm.data.range(0, 0), sm.data.range(2, 4)))[1] == 2)
local loader = sm.data.stream(sm.data.chain(sm.data.range(1, 4), sm.data.range(10, 13)), { batch_size = 2 })
local first = loader()
assert(first[1] == 1 and first[2] == 2)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.chain(sm.data.range(1, 4), sm.data.range(10, 13)), { batch_size = 2 })
    :load_state_dict(saved)
local second = resumed()
assert(second[1] == 3 and second[2] == 10)
local third = resumed()
assert(third[1] == 11 and third[2] == 12 and resumed() == nil)
local probe = sm.data.chain(sm.data.range(1, 3), sm.data.range(4, 6))
local cursor = probe:initial_cursor()
check.fails("out of range", function() probe:read({ version = 1, index = 3, source = cursor.source }) end)
check.fails("unknown chain source cursor field", function()
    probe:read({ version = 1, index = 1, source = cursor.source, extra = 1 })
end)
probe:close()
probe:close()
check.fails("chain source is closed", function() probe:read(cursor) end)
check.fails("at least one source", function() sm.data.chain({}) end)
check.fails("implement fingerprint", function() sm.data.chain({ sm.data.range(1, 3), {} }) end)
local concat_source = sm.data.concat(sm.data.range(1, 2), sm.data.range(3, 4))
assert(concat_source:fingerprint():match("^chain%-v1:") ~= nil)
assert(#drain(concat_source) == 2)
print("PASS chained/concat source concatenation, streaming resume, validation, and close")
