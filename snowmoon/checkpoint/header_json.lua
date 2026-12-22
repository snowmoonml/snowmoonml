-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Safetensors headers use objects, arrays, strings, and unsigned integers.
local json = {}
json.object, json.array = {}, {}
local max_integer = "9007199254740991"

local function utf8(code)
    if code < 0x80 then return string.char(code) end
    if code < 0x800 then return string.char(0xc0 + math.floor(code / 64), 0x80 + code % 64) end
    if code < 0x10000 then
        return string.char(0xe0 + math.floor(code / 4096), 0x80 + math.floor(code / 64) % 64, 0x80 + code % 64)
    end
    return string.char(0xf0 + math.floor(code / 262144), 0x80 + math.floor(code / 4096) % 64,
        0x80 + math.floor(code / 64) % 64, 0x80 + code % 64)
end

local function validate_utf8(value)
    local i = 1
    while true do
        i = value:find("[\128-\255]", i)
        if not i then return value end
        local a, b, c, d = value:byte(i, i + 3)
        assert(a >= 0xc2 and a <= 0xf4 and b and b >= 0x80 and b <= 0xbf,
            "invalid UTF-8 in Safetensors header")
        i = i + 2
        if a >= 0xe0 then
            assert(c and c >= 0x80 and c <= 0xbf and (a ~= 0xe0 or b >= 0xa0)
                and (a ~= 0xed or b <= 0x9f), "invalid UTF-8 in Safetensors header")
            i = i + 1
        end
        if a >= 0xf0 then
            assert(d and d >= 0x80 and d <= 0xbf and (a ~= 0xf0 or b >= 0x90)
                and (a ~= 0xf4 or b <= 0x8f), "invalid UTF-8 in Safetensors header")
            i = i + 1
        end
    end
end

local escapes = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }

function json.quote(value)
    validate_utf8(value)
    return '"' .. value:gsub('[%z\1-\31"\\]', function(character)
        if character == '"' or character == "\\" then return "\\" .. character end
        return ("\\u%04x"):format(character:byte())
    end) .. '"'
end

function json.decode(source, document)
    local pos = 1
    local function next_token()
        local _, last = source:find("^[ \t\r\n]*", pos)
        pos = last + 1
        return source:sub(pos, pos)
    end
    local function unicode()
        local hex = source:sub(pos, pos + 3)
        assert(#hex == 4 and hex:match("^%x+$"), "invalid Unicode escape in Safetensors header")
        pos = pos + 4
        return tonumber(hex, 16)
    end
    local function string_value()
        local parts = {}
        pos = pos + 1
        while true do
            local stop = assert(source:find('[%z\1-\31"\\]', pos), "unterminated string in Safetensors header")
            parts[#parts + 1] = source:sub(pos, stop - 1)
            local token = source:sub(stop, stop)
            pos = stop + 1
            if token == '"' then return validate_utf8(table.concat(parts)) end
            assert(token == "\\", "unescaped control character in Safetensors header")
            local escape = source:sub(pos, pos)
            pos = pos + 1
            if escape == "u" then
                local code = unicode()
                if code >= 0xd800 and code <= 0xdbff then
                    assert(source:sub(pos, pos + 1) == "\\u", "unpaired surrogate in Safetensors header")
                    pos = pos + 2
                    local low = unicode()
                    assert(low >= 0xdc00 and low <= 0xdfff, "unpaired surrogate in Safetensors header")
                    code = 0x10000 + (code - 0xd800) * 1024 + low - 0xdc00
                end
                assert(code < 0xdc00 or code > 0xdfff, "unpaired surrogate in Safetensors header")
                parts[#parts + 1] = utf8(code)
            else
                parts[#parts + 1] = assert(escapes[escape], "invalid escape in Safetensors header")
            end
        end
    end
    local function read(depth)
        assert(depth <= 3, "Safetensors header is nested too deeply")
        local token = next_token()
        if token == '"' then return string_value() end
        if token:match("^%d$") then
            local digits = source:match("^%d+", pos)
            assert(#digits == 1 or digits:sub(1, 1) ~= "0", "invalid integer in Safetensors header")
            assert(#digits < #max_integer or (#digits == #max_integer and digits <= max_integer),
                "integer exceeds exact range in Safetensors header")
            pos = pos + #digits
            return tonumber(digits)
        end
        assert(token == "{" or token == "[", "invalid value in Safetensors header")
        local object = token == "{"
        local closing = object and "}" or "]"
        local result = setmetatable({}, object and json.object or json.array)
        pos = pos + 1
        if next_token() ~= closing then
            while true do
                if object then
                    assert(next_token() == '"', "expected object key in Safetensors header")
                    local key = string_value()
                    assert(result[key] == nil, "duplicate key in Safetensors header: " .. key)
                    assert(next_token() == ":", "expected colon in Safetensors header")
                    pos = pos + 1
                    result[key] = read(depth + 1)
                else
                    result[#result + 1] = read(depth + 1)
                end
                if next_token() == closing then break end
                assert(next_token() == ",", "expected comma in Safetensors header")
                pos = pos + 1
            end
        end
        pos = pos + 1
        return result
    end
    if document then next_token() end
    assert(source:sub(pos, pos) == "{", "expected Safetensors header object")
    local result = read(0)
    if document then next_token() end
    assert(source:find("^ *$", pos), "unexpected data after Safetensors header")
    return result
end

return json
