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

local repeated = sm.data.repeat_each(sm.data.range(1, 4), { times = 2 })
assert(repeated:fingerprint() == "repeat-each-v1:times=2:range-v1:first=1:stop=4:step=1:count=3")
local values = drain(repeated)
assert(#values == 6 and values[1] == 1 and values[2] == 1 and values[3] == 2
    and values[4] == 2 and values[5] == 3 and values[6] == 3)
assert(#drain(sm.data.repeat_each(sm.data.range(1, 3))) == 2)
assert(#drain(sm.data.repeat_each(sm.data.range(0, 0), { times = 3 })) == 0)
local loader = sm.data.stream(sm.data.repeat_each(sm.data.range(1, 4), { times = 2 }), { batch_size = 2 })
local first = loader()
assert(first[1] == 1 and first[2] == 1)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.repeat_each(sm.data.range(1, 4), { times = 2 }), { batch_size = 2 })
    :load_state_dict(saved)
local second = resumed()
assert(second[1] == 2 and second[2] == 2)
local third = resumed()
assert(third[1] == 3 and third[2] == 3 and resumed() == nil)
local probe = sm.data.repeat_each(sm.data.range(1, 3), { times = 2 })
local cursor = probe:initial_cursor()
check.fails("unknown repeat_each source cursor field", function()
    probe:read({ version = 1, source = cursor.source, remaining = 0, extra = 1 })
end)
check.fails("remaining exceeds times", function()
    probe:read({ version = 1, source = cursor.source, next_source = cursor.source, remaining = 2 })
end)
check.fails("requires next_source while repeating", function()
    probe:read({ version = 1, source = cursor.source, remaining = 1 })
end)
check.fails("must be absent when not repeating", function()
    probe:read({ version = 1, source = cursor.source, next_source = cursor.source, remaining = 0 })
end)
probe:close()
probe:close()
check.fails("repeat_each source is closed", function() probe:read(cursor) end)
check.fails("times must be an exact integer", function()
    sm.data.repeat_each(sm.data.range(1, 3), { times = 0 })
end)
check.fails("unknown repeat_each source option", function()
    sm.data.repeat_each(sm.data.range(1, 3), { extra = 1 })
end)
check.fails("must implement fingerprint", function() sm.data.repeat_each({}) end)
print("PASS repeat_each source repetition, streaming resume, validation, and close")
