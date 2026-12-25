-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local cursor_fields = { version = true, index = true, source = true }
local metatable = { __index = methods }

local function copy_value(value, depth)
    assert(depth <= 29, "enumerate source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "enumerate source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid enumerate source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "enumerate source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "enumerate source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid enumerate source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown enumerate source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported enumerate source cursor version")
    assert(type(cursor.index) == "number" and cursor.index >= 0 and cursor.index < 2^53
        and cursor.index % 1 == 0, "enumerate source cursor index must be a non-negative integer")
    copy_value(cursor.source, 0)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(copy_value(cursor.source, 0))
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, index = 0, source = copy_value(self._source:initial_cursor(), 0) }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local record, next_cursor = self._source:read(copy_value(cursor.source, 0))
    if record == nil then return nil end
    local index = cursor.index + 1
    assert(index < 2^53, "enumerate source index exceeds exact integer range")
    return { index = index, value = record },
        { version = 1, index = index, source = next_cursor }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source)
    capture.require_eager("opening an enumerated source")
    replay.reject("opening an enumerated source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "enumerate source must implement fingerprint(), initial_cursor(), and read(cursor)")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "",
        "enumerate source fingerprint must be a nonempty string")
    return setmetatable({ _source = source, _identity = "enumerate-v1:" .. identity, _closed = false }, metatable)
end
