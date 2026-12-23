-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local check = require("tests.check")

local document = '{\n  "text": "caf\\u00e9 \\u263a \\ud83c\\udf0d \\n \\"quoted\\" \\\\ \\/",\n'
    .. '  "nested": [1, -2.5, 1.25e+2, true, false, null, {"empty": {}}],\n'
    .. '  "nul": "a\\u0000b"\n}'
local value = json.decode(document)
assert(getmetatable(value) == json.object)
assert(getmetatable(value.nested) == json.array)
assert(getmetatable(value.nested[7]) == json.object)
assert(value.text == "café ☺ 🌍 \n \"quoted\" \\ /")
assert(value.nested[1] == 1 and value.nested[2] == -2.5 and value.nested[3] == 125)
assert(value.nested[4] == true and value.nested[5] == false and value.nested[6] == json.null)
assert(next(value.nested[7].empty) == nil and getmetatable(value.nested[7].empty) == json.object)
assert(value.nul == "a\0b" and tostring(json.null) == "null")
assert(#json.decode("[]") == 0 and next(json.decode("{}")) == nil)

local deep_ok = string.rep("[", 64) .. string.rep("]", 64)
assert(#json.decode(deep_ok) == 1)
check.fails("nested too deeply", function() json.decode("[" .. deep_ok .. "]") end)
check.fails("nested too deeply", function()
    json.decode("[[1]]", { max_depth = 1 })
end)
check.fails("JSON source must be a string", function() json.decode({}) end)
check.fails("unknown JSON option", function() json.decode("{}", { extra = true }) end)
check.fails("JSON max_depth must be a positive", function() json.decode("{}", { max_depth = 0 }) end)

local invalid = {
    "", " ", "{", "[", "{\"a\":}", "{\"a\":1,}", "[1,]", "{\"a\":0,\"a\":1}",
    "{\"a\":1} trailing", "\"unterminated", "\"raw\nnewline\"", "\"\\q\"", "\"\\u12\"",
    "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"", "\"\\ud83c\\udf0d\\ud83c\"",
    "01", "-", "-01", "1.", "1e", "1e+", ".5", "+1", "NaN", "Infinity", "1e999",
    "nul", "True", "False", "{1:2}", "[1 2]", "{\"a\" 1}", "{\"a\":1 \"b\":2}",
    "\"\255\"", "{\"a\":\"\192\175\"}",
}
for _, source in ipairs(invalid) do
    local ok, message = pcall(json.decode, source)
    assert(not ok, "expected JSON failure for " .. string.format("%q", source))
    assert(tostring(message):find("invalid JSON", 1, true), tostring(message))
end

-- Unicode escape boundary values and surrogate pairs.
assert(json.decode('"\\u0000\\u007f\\u0080\\u07ff\\u0800\\uffff"') == "\0\127\194\128\223\191\224\160\128\239\191\191")
assert(json.decode('"\\ud800\\udc00"') == "\240\144\128\128")
assert(json.decode('"\\udbff\\udfff"') == "\244\143\191\191")

print("PASS cpu strict JSON parser, Unicode escapes, and validation")
