-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Strict RFC 8259 JSON parser for host-side configuration files.
local json = {}
json.object, json.array = {}, {}
json.null = setmetatable({}, { __tostring = function() return "null" end })

local escapes = {
    ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t",
}

local function utf8_encode(cp)
    if cp < 0x80 then return string.char(cp) end
    if cp < 0x800 then return string.char(0xC0 + math.floor(cp / 64), 0x80 + cp % 64) end
    if cp < 0x10000 then
        return string.char(0xE0 + math.floor(cp / 4096), 0x80 + math.floor(cp / 64) % 64, 0x80 + cp % 64)
    end
    return string.char(0xF0 + math.floor(cp / 262144), 0x80 + math.floor(cp / 4096) % 64,
        0x80 + math.floor(cp / 64) % 64, 0x80 + cp % 64)
end

local function validate_utf8(value)
    local index = 1
    while index <= #value do
        local first = value:byte(index)
        if first < 0x80 then
            index = index + 1
        else
            local length, minimum, cp
            if first >= 0xC2 and first <= 0xDF then
                length, minimum, cp = 2, 0x80, first - 0xC0
            elseif first >= 0xE0 and first <= 0xEF then
                length, minimum, cp = 3, 0x800, first - 0xE0
            elseif first >= 0xF0 and first <= 0xF4 then
                length, minimum, cp = 4, 0x10000, first - 0xF0
            else
                return false
            end
            if index + length - 1 > #value then return false end
            for offset = 2, length do
                local continuation = value:byte(index + offset - 1)
                if continuation < 0x80 or continuation > 0xBF then return false end
                cp = cp * 64 + continuation - 0x80
            end
            if cp < minimum or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF) then return false end
            index = index + length
        end
    end
    return true
end

function json.decode(source, options)
    assert(type(source) == "string", "JSON source must be a string")
    options = options or {}
    assert(type(options) == "table", "JSON options must be a table")
    for key in pairs(options) do
        assert(key == "max_depth", "unknown JSON option: " .. tostring(key))
    end
    local max_depth = options.max_depth or 64
    assert(type(max_depth) == "number" and max_depth >= 1 and max_depth < 2^53 and max_depth % 1 == 0,
        "JSON max_depth must be a positive exact integer")

    local pos = 1
    local length = #source
    local function fail(message, at)
        error(("invalid JSON at byte %d: %s"):format(at or pos, message), 2)
    end
    local function peek()
        local byte = source:byte(pos)
        while byte == 0x20 or byte == 0x09 or byte == 0x0A or byte == 0x0D do
            pos = pos + 1
            byte = source:byte(pos)
        end
        return byte
    end
    local function expect(byte, message)
        if source:byte(pos) ~= byte then fail(message or "unexpected character") end
        pos = pos + 1
    end
    local function unicode()
        local hex = source:sub(pos, pos + 3)
        if #hex ~= 4 or not hex:match("^%x%x%x%x$") then fail("invalid Unicode escape") end
        pos = pos + 4
        return tonumber(hex, 16)
    end
    local function string_value()
        expect(0x22, "expected string")
        local parts = {}
        while true do
            local stop = source:find('[%z\1-\31"\\]', pos)
            if not stop then fail("unterminated string") end
            if stop > pos then
                local literal = source:sub(pos, stop - 1)
                if not validate_utf8(literal) then fail("invalid UTF-8 in string", pos) end
                parts[#parts + 1] = literal
            end
            local token = source:byte(stop)
            pos = stop + 1
            if token == 0x22 then return table.concat(parts) end
            if token ~= 0x5C then fail("unescaped control character in string", stop) end
            local escape = source:sub(pos, pos)
            pos = pos + 1
            if escape == "u" then
                local code = unicode()
                if code >= 0xD800 and code <= 0xDBFF then
                    if source:sub(pos, pos + 1) ~= "\\u" then fail("unpaired surrogate in string") end
                    pos = pos + 2
                    local low = unicode()
                    if low < 0xDC00 or low > 0xDFFF then fail("unpaired surrogate in string") end
                    code = 0x10000 + (code - 0xD800) * 1024 + low - 0xDC00
                elseif code >= 0xDC00 and code <= 0xDFFF then
                    fail("unpaired surrogate in string")
                end
                parts[#parts + 1] = utf8_encode(code)
            else
                local value = escapes[escape]
                if value == nil then fail("invalid escape sequence") end
                parts[#parts + 1] = value
            end
        end
    end
    local function number_value()
        local start = pos
        if source:byte(pos) == 0x2D then pos = pos + 1 end
        local digit = source:byte(pos)
        if digit == 0x30 then
            pos = pos + 1
            local next_digit = source:byte(pos)
            if next_digit and next_digit >= 0x30 and next_digit <= 0x39 then
                fail("leading zero in number", start)
            end
        elseif digit and digit >= 0x31 and digit <= 0x39 then
            while true do
                digit = source:byte(pos)
                if digit and digit >= 0x30 and digit <= 0x39 then pos = pos + 1 else break end
            end
        else
            fail("invalid number", start)
        end
        if source:byte(pos) == 0x2E then
            pos = pos + 1
            local first = source:byte(pos)
            if not first or first < 0x30 or first > 0x39 then fail("invalid fraction in number", start) end
            while true do
                digit = source:byte(pos)
                if digit and digit >= 0x30 and digit <= 0x39 then pos = pos + 1 else break end
            end
        end
        local exponent = source:byte(pos)
        if exponent == 0x65 or exponent == 0x45 then
            pos = pos + 1
            local sign = source:byte(pos)
            if sign == 0x2B or sign == 0x2D then pos = pos + 1 end
            local first = source:byte(pos)
            if not first or first < 0x30 or first > 0x39 then fail("invalid exponent in number", start) end
            while true do
                digit = source:byte(pos)
                if digit and digit >= 0x30 and digit <= 0x39 then pos = pos + 1 else break end
            end
        end
        local text = source:sub(start, pos - 1)
        local value = tonumber(text)
        if value == nil or value ~= value or value == math.huge or value == -math.huge then
            fail("number is out of range", start)
        end
        return value
    end
    local read
    read = function(depth)
        local token = peek()
        if token == nil then fail("unexpected end of input") end
        if token == 0x22 then return string_value() end
        if token == 0x7B or token == 0x5B then
            if depth >= max_depth then fail("nested too deeply") end
            local object = token == 0x7B
            local result = setmetatable({}, object and json.object or json.array)
            local closing = object and 0x7D or 0x5D
            pos = pos + 1
            if peek() ~= closing then
                while true do
                    if object then
                        if peek() ~= 0x22 then fail("expected object key") end
                        local key = string_value()
                        if result[key] ~= nil then fail("duplicate object key: " .. key) end
                        if peek() ~= 0x3A then fail("expected colon after object key") end
                        pos = pos + 1
                        result[key] = read(depth + 1)
                    else
                        result[#result + 1] = read(depth + 1)
                    end
                    local next_token = peek()
                    if next_token == closing then break end
                    if next_token ~= 0x2C then fail("expected comma or closing delimiter") end
                    pos = pos + 1
                end
            end
            pos = pos + 1
            return result
        end
        if token == 0x74 then
            if source:sub(pos, pos + 3) ~= "true" then fail("invalid literal") end
            pos = pos + 4
            return true
        end
        if token == 0x66 then
            if source:sub(pos, pos + 4) ~= "false" then fail("invalid literal") end
            pos = pos + 5
            return false
        end
        if token == 0x6E then
            if source:sub(pos, pos + 3) ~= "null" then fail("invalid literal") end
            pos = pos + 4
            return json.null
        end
        if token == 0x2D or (token >= 0x30 and token <= 0x39) then return number_value() end
        fail("unexpected character")
    end

    local result = read(0)
    if peek() ~= nil then fail("trailing data after JSON value") end
    return result
end

local function quote_string(value)
    assert(validate_utf8(value), "JSON string must be valid UTF-8")
    return '"' .. value:gsub('[%z\1-\31"\\]', function(character)
        if character == '"' then return '\\"' end
        if character == "\\" then return "\\\\" end
        if character == "\b" then return "\\b" end
        if character == "\f" then return "\\f" end
        if character == "\n" then return "\\n" end
        if character == "\r" then return "\\r" end
        if character == "\t" then return "\\t" end
        return ("\\u%04x"):format(character:byte())
    end) .. '"'
end

local function encode_number(value)
    assert(value == value and value ~= math.huge and value ~= -math.huge,
        "JSON numbers must be finite")
    return ("%.17g"):format(value)
end

function json.encode(value, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "JSON encode options must be a table")
    for key in pairs(options) do
        assert(key == "max_depth" or key == "indent", "unknown JSON encode option: " .. tostring(key))
    end
    local max_depth = options.max_depth or 64
    assert(type(max_depth) == "number" and max_depth >= 1 and max_depth < 2^53 and max_depth % 1 == 0,
        "JSON max_depth must be a positive exact integer")
    local indent = options.indent
    if indent ~= nil then
        assert(type(indent) == "number" and indent >= 0 and indent < 2^53 and indent % 1 == 0,
            "JSON indent must be a non-negative exact integer")
    end
    local pretty = indent ~= nil
    local function line_prefix(depth) return "\n" .. string.rep(" ", indent * depth) end
    local active = {}
    local function encode(current, depth)
        if current == json.null then return "null" end
        local kind = type(current)
        if kind == "nil" then error("JSON value cannot be nil; use json.null", 0) end
        if kind == "boolean" then return current and "true" or "false" end
        if kind == "number" then return encode_number(current) end
        if kind == "string" then return quote_string(current) end
        if kind ~= "table" then error("unsupported JSON value type: " .. kind, 0) end
        assert(not active[current], "JSON encode cannot serialize cyclic tables")
        assert(depth < max_depth, "JSON value exceeds max_depth")
        active[current] = true
        local meta = getmetatable(current)
        assert(meta == nil or meta == json.array or meta == json.object,
            "JSON encode expects plain tables or json.array/json.object")
        local array = meta == json.array
        if meta == nil then
            local count, only_positive = 0, true
            for key in pairs(current) do
                count = count + 1
                if type(key) ~= "number" or key < 1 or key >= 2^53 or key % 1 ~= 0 then
                    only_positive = false
                    break
                end
            end
            if only_positive and count > 0 then
                for index = 1, count do
                    if current[index] == nil then only_positive = false break end
                end
                array = only_positive and count == #current
            end
        end
        local parts = {}
        local child_prefix = pretty and line_prefix(depth + 1) or ""
        if array then
            for index = 1, #current do
                assert(current[index] ~= nil, "JSON arrays must not contain nil holes")
                parts[index] = child_prefix .. encode(current[index], depth + 1)
            end
            active[current] = nil
            if #current == 0 then return "[]" end
            return "[" .. table.concat(parts, ",") .. (pretty and line_prefix(depth) or "") .. "]"
        end
        local keys = {}
        for key in pairs(current) do
            assert(type(key) == "string", "JSON object keys must be strings")
            keys[#keys + 1] = key
        end
        table.sort(keys)
        for index, key in ipairs(keys) do
            parts[index] = child_prefix .. quote_string(key) .. (pretty and ": " or ":")
                .. encode(current[key], depth + 1)
        end
        active[current] = nil
        if #keys == 0 then return "{}" end
        return "{" .. table.concat(parts, ",") .. (pretty and line_prefix(depth) or "") .. "}"
    end
    return encode(value, 0)
end

return json
