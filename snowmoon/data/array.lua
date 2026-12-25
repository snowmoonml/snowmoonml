-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true }
local metatable = { __index = methods }

local function assert_open(self)
    assert(not self._closed, "array source is closed")
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return 0
end

function methods:validate_cursor(offset)
    assert_open(self)
    assert(type(offset) == "number" and offset >= 0 and offset <= self._size and offset % 1 == 0,
        "invalid array source cursor")
end

function methods:read(offset)
    assert_open(self)
    self:validate_cursor(offset)
    if offset == self._size then return nil end
    return self._values[offset + 1], offset + 1
end

function methods:close()
    if self._closed then return end
    self._closed = true
    self._values = nil
end

return function(values, options)
    capture.require_eager("opening an array source")
    replay.reject("opening an array source")
    assert(type(values) == "table" and not getmetatable(values), "array source expects a plain dense array")
    local count = 0
    for key in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0,
            "array source expects a dense array")
        count = count + 1
    end
    assert(count == #values, "array source expects a dense array")
    assert(options == nil or type(options) == "table", "array source options must be a table")
    options = options or {}
    for key in next, options do
        assert(fields[key], "unknown array source option: " .. tostring(key))
    end
    local copy = {}
    for index = 1, count do copy[index] = values[index] end
    local identity
    if options.fingerprint ~= nil then
        assert(type(options.fingerprint) == "string" and options.fingerprint ~= "",
            "array source fingerprint must be a nonempty string")
        identity = options.fingerprint
    else
        local a, b, length = 0, 0, 0
        local function feed(text)
            length = length + #text
            for index = 1, #text do
                local byte = text:byte(index)
                a = (a * 257 + byte) % 2147483647
                b = (b * 65599 + byte) % 2147483629
            end
        end
        local function visit(value, depth)
            assert(depth <= 29, "array source automatic fingerprint is nested too deeply")
            local kind = type(value)
            if kind == "string" then
                feed("s" .. #value .. ":"); feed(value)
            elseif kind == "number" then
                assert(value == value and math.abs(value) < math.huge,
                    "array source automatic fingerprint requires finite data")
                feed("n" .. string.format("%.17g", value) .. ";")
            elseif kind == "boolean" then
                feed(value and "t" or "f")
            elseif kind == "table" then
                assert(not getmetatable(value),
                    "array source automatic fingerprint requires plain data; pass fingerprint explicitly")
                local keys = {}
                for key in pairs(value) do
                    assert(type(key) == "string" or (type(key) == "number" and math.abs(key) < math.huge),
                        "array source automatic fingerprint requires plain data; pass fingerprint explicitly")
                    keys[#keys + 1] = key
                end
                table.sort(keys, function(left, right)
                    local lt, rt = type(left), type(right)
                    if lt ~= rt then return lt < rt end
                    return left < right
                end)
                feed("t" .. #keys .. "{")
                for _, key in ipairs(keys) do
                    visit(key, depth + 1)
                    visit(value[key], depth + 1)
                    feed(";")
                end
                feed("}")
            else
                error("array source automatic fingerprint requires plain data; pass fingerprint explicitly", 0)
            end
        end
        visit(copy, 0)
        identity = string.format("auto-%d-%d-%d", length, a, b)
    end
    return setmetatable({
        _values = copy, _size = count, _identity = "array-v1:" .. identity, _closed = false,
    }, metatable)
end
