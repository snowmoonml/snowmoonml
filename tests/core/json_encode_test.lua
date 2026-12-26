-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local json = require("snowmoon.core.json")
assert(sm.json == json)
assert(sm.json.encode({ a = 1 }) == '{"a":1}')
local check = require("tests.check")

local function array(values) return setmetatable(values or {}, json.array) end
local function object(values) return setmetatable(values or {}, json.object) end

assert(json.encode(nil == nil and true) == "true")
assert(json.encode(false) == "false")
assert(json.encode(42) == "42")
assert(json.encode(-1.5) == "-1.5")
assert(json.encode(json.null) == "null")
assert(json.encode("a\n\"\\\t") == '"a\\n\\"\\\\\\t"')
assert(json.encode("é") == '"é"')
assert(json.encode(array()) == "[]")
assert(json.encode(object()) == "{}")
assert(json.encode({ 1, 2, 3 }) == "[1,2,3]")
assert(json.encode({ z = 1, a = 2 }) == '{"a":2,"z":1}')
assert(json.encode(object({ a = array({ 1, 2 }), n = json.null })) == '{"a":[1,2],"n":null}')
local decoded = json.decode(json.encode(object({
    text = "line\né", list = array({ 1, true, json.null }), nested = { value = -2.25 },
})))
assert(decoded.text == "line\né" and decoded.list[1] == 1 and decoded.list[2] == true
    and decoded.list[3] == json.null and decoded.nested.value == -2.25)

check.fails("JSON value cannot be nil", function() json.encode(nil) end)
check.fails("numbers must be finite", function() json.encode(0 / 0) end)
check.fails("numbers must be finite", function() json.encode(math.huge) end)
local cyclic = {}
cyclic.self = cyclic
check.fails("cyclic tables", function() json.encode(cyclic) end)
check.fails("keys must be strings", function() json.encode({ [1] = 1, a = 2 }) end)
check.fails("valid UTF-8", function() json.encode("\255") end)
check.fails("exceeds max_depth", function()
    local nested = {}
    local current = nested
    for _ = 1, 70 do current.next = {} current = current.next end
    json.encode(nested)
end)
check.fails("max_depth must be a positive", function() json.encode({}, { max_depth = 0 }) end)
assert(json.encode(object({ b = array({ 1, 2 }), a = object({}) }), { indent = 2 })
    == '{\n  "a": {},\n  "b": [\n    1,\n    2\n  ]\n}')
assert(json.encode(array({ 1, object({ x = true }) }), { indent = 0 }) == '[\n1,\n{\n"x": true\n}\n]')
local pretty = json.encode(object({ name = "snow", values = array({ 1, 2 }) }), { indent = 2 })
assert(json.decode(pretty).name == "snow" and json.decode(pretty).values[2] == 2)
check.fails("JSON indent must be a non-negative exact integer", function() json.encode({}, { indent = -1 }) end)
check.fails("JSON indent must be a non-negative exact integer", function() json.encode({}, { indent = 1.5 }) end)
check.fails("unknown JSON encode option", function() json.encode({}, { extra = 1 }) end)
check.fails("unsupported JSON value type", function() json.encode(function() end) end)
local bad = setmetatable({}, {})
check.fails("plain tables", function() json.encode(bad) end)
print("PASS JSON encode/decode round-trips, escaping, arrays/objects, and validation")
