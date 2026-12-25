-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { map_id = true, map = true }
local cursor_fields = { version = true, source = true }
local metatable = { __index = methods }

local function copy_value(value, depth)
    assert(depth <= 29, "map source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "map source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid map source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "map source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "map source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid map source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown map source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported map source cursor version")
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
    return { version = 1, source = copy_value(self._source:initial_cursor(), 0) }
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
    local mapped = self._map(record)
    assert(mapped ~= nil, "map source transform must return a non-nil record")
    return mapped, { version = 1, source = next_cursor }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a mapped source")
    replay.reject("opening a mapped source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "map source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "map source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown map source option: " .. tostring(key))
    end
    local map_id, map = options.map_id, options.map
    assert(type(map) == "function" and type(map_id) == "string" and map_id ~= "",
        "map source requires a function and a nonempty map_id")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "map source fingerprint must be a nonempty string")
    return setmetatable({
        _source = source, _map = map, _map_id = map_id,
        _identity = "map-v1:" .. map_id .. ":" .. identity, _closed = false,
    }, metatable)
end
