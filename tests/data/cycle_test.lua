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

local repeated = sm.data.cycle(sm.data.range(1, 4), { times = 2 })
assert(repeated:fingerprint() == "cycle-v1:times=2:range-v1:first=1:stop=4:step=1:count=3")
local values = drain(repeated)
assert(#values == 6 and values[1] == 1 and values[3] == 3 and values[4] == 1 and values[6] == 3)
assert(#drain(sm.data.cycle(sm.data.range(1, 4))) == 3)
assert(#drain(sm.data.cycle(sm.data.range(0, 0), { times = 4 })) == 0)

local loader = sm.data.stream(sm.data.cycle(sm.data.range(1, 4), { times = 2 }), { batch_size = 2 })
local first = loader()
assert(first[1] == 1 and first[2] == 2)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.cycle(sm.data.range(1, 4), { times = 2 }), { batch_size = 2 })
    :load_state_dict(saved)
local second = resumed()
assert(second[1] == 3 and second[2] == 1)
local third = resumed()
assert(third[1] == 2 and third[2] == 3 and resumed() == nil)
check.fails("dataset fingerprint mismatch", function()
    sm.data.stream(sm.data.cycle(sm.data.range(1, 5), { times = 2 }), { batch_size = 2 })
        :load_state_dict(saved)
end)
local source = sm.data.cycle(sm.data.range(1, 4), { times = 2 })
local cursor = source:initial_cursor()
check.fails("unknown cycle source cursor field", function()
    local bad = { version = 1, cycle = 0, source = cursor.source, extra = 1 }
    source:read(bad)
end)
check.fails("cycle exceeds repeat count", function()
    source:read({ version = 1, cycle = 2, source = cursor.source })
end)
source:close()
source:close()
check.fails("cycle source is closed", function() source:read(cursor) end)
check.fails("cycle source is closed", function() source:fingerprint() end)
check.fails("times must be an exact integer", function()
    sm.data.cycle(sm.data.range(1, 4), { times = 0 })
end)
check.fails("unknown cycle source option", function()
    sm.data.cycle(sm.data.range(1, 4), { extra = 1 })
end)
print("PASS finite cycle source values, stream resume, validation, and close")
