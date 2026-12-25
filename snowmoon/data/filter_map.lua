-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { filter_id = true, predicate = true, map_id = true, map = true }
local cursor_fields = { version = true, source = true }
local metatable = { __index = methods }

local function copy_value(value, depth)
    assert(depth <= 29, "filter_map source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "filter_map source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid filter_map source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "filter_map source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "filter_map source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid filter_map source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown filter_map source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported filter_map source cursor version")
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
    local inner = copy_value(cursor.source, 0)
    while true do
        local record, next_cursor = self._source:read(copy_value(inner, 0))
        if record == nil then return nil end
        local keep = self._predicate(record)
        assert(type(keep) == "boolean", "filter_map source predicate must return a boolean")
        if keep then
            local mapped = self._map(record)
            assert(mapped ~= nil, "filter_map source map must return a non-nil value")
            return mapped, { version = 1, source = next_cursor }
        end
        inner = next_cursor
    end
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a filter_map source")
    replay.reject("opening a filter_map source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "filter_map source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "filter_map source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown filter_map source option: " .. tostring(key))
    end
    local filter_id, predicate = options.filter_id, options.predicate
    local map_id, map = options.map_id, options.map
    assert(type(predicate) == "function" and type(filter_id) == "string" and filter_id ~= "",
        "filter_map source requires a predicate function and a nonempty filter_id")
    assert(type(map) == "function" and type(map_id) == "string" and map_id ~= "",
        "filter_map source requires a map function and a nonempty map_id")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "filter_map source fingerprint must be a nonempty string")
    return setmetatable({
        _source = source, _predicate = predicate, _map = map, _filter_id = filter_id, _map_id = map_id,
        _identity = "filter-map-v1:" .. filter_id .. ":" .. map_id .. ":" .. identity, _closed = false,
    }, metatable)
end
