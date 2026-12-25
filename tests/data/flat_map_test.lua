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

local source = sm.data.flat_map(sm.data.range(1, 5), {
    map_id = "expand-v1",
    map = function(value)
        if value == 2 then return {} end
        if value == 3 then return { value * 10, value * 100 } end
        return { value }
    end,
})
assert(source:fingerprint() == "flat-map-v1:expand-v1:range-v1:first=1:stop=5:step=1:count=4")
local values = drain(source)
assert(#values == 4 and values[1] == 1 and values[2] == 30 and values[3] == 300 and values[4] == 4)
local loader = sm.data.stream(sm.data.flat_map(sm.data.range(1, 4), {
    map_id = "expand-v1", map = function(value) return { value, value * 10 } end,
}), { batch_size = 2 })
local first = loader()
assert(first[1] == 1 and first[2] == 10)
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.flat_map(sm.data.range(1, 4), {
    map_id = "expand-v1", map = function(value) return { value, value * 10 } end,
}), { batch_size = 2 }):load_state_dict(saved)
local second = resumed()
assert(second[1] == 2 and second[2] == 20)
local third = resumed()
assert(third[1] == 3 and third[2] == 30 and resumed() == nil)
local probe = sm.data.flat_map(sm.data.range(1, 3), { map_id = "m", map = function(v) return { v, v + 1 } end })
local cursor = probe:initial_cursor()
check.fails("unknown flat_map source cursor field", function()
    probe:read({ version = 1, source = cursor.source, index = 0, extra = 1 })
end)
check.fails("index must be zero", function()
    probe:read({ version = 1, source = cursor.source, index = 2 })
end)
check.fails("repeating index must be >= 2", function()
    probe:read({ version = 1, source = cursor.source, next_source = cursor.source, index = 1 })
end)
probe:close()
probe:close()
check.fails("flat_map source is closed", function() probe:read(cursor) end)
check.fails("nonempty map_id", function()
    sm.data.flat_map(sm.data.range(1, 3), { map_id = "", map = function(v) return { v } end })
end)
check.fails("dense array", function()
    local bad = sm.data.flat_map(sm.data.range(1, 3), { map_id = "bad", map = function() return { [2] = 1 } end })
    bad:read(bad:initial_cursor())
end)
print("PASS flat_map source expansion, empty outputs, resume, validation, and close")
