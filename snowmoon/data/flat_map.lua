-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { map_id = true, map = true }
local cursor_fields = { version = true, source = true, next_source = true, index = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "flat_map source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "flat_map source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "flat_map source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid flat_map source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "flat_map source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "flat_map source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid flat_map source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown flat_map source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported flat_map source cursor version")
    copy_value(cursor.source, 0)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(copy_value(cursor.source, 0))
    end
    integer(cursor.index, "cursor index", 0)
    if cursor.next_source ~= nil then
        copy_value(cursor.next_source, 0)
        if type(self._source.validate_cursor) == "function" then
            self._source:validate_cursor(copy_value(cursor.next_source, 0))
        end
        assert(cursor.index >= 2, "flat_map source cursor repeating index must be >= 2")
    else
        assert(cursor.index == 0, "flat_map source cursor index must be zero at record boundary")
    end
end

local function expand(self, record)
    local values = self._map(record)
    assert(type(values) == "table", "flat_map source map must return a dense array")
    local count = 0
    for key in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0,
            "flat_map source map must return a dense array of records")
        count = count + 1
    end
    assert(count == #values, "flat_map source map must return a dense array of records")
    return values
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, source = copy_value(self._source:initial_cursor(), 0), index = 0 }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    if cursor.next_source ~= nil then
        local record = self._source:read(copy_value(cursor.source, 0))
        assert(record ~= nil, "flat_map source changed between expanded reads")
        local values = expand(self, record)
        assert(cursor.index <= #values, "flat_map source expansion changed between reads")
        local index = cursor.index
        if index == #values then
            return values[index], { version = 1, source = copy_value(cursor.next_source, 0), index = 0 }
        end
        return values[index], { version = 1, source = copy_value(cursor.source, 0),
            next_source = copy_value(cursor.next_source, 0), index = index + 1 }
    end
    local source_cursor = copy_value(cursor.source, 0)
    while true do
        local record, next_cursor = self._source:read(copy_value(source_cursor, 0))
        if record == nil then return nil end
        local values = expand(self, record)
        local count = #values
        if count > 0 then
            if count == 1 then
                return values[1], { version = 1, source = copy_value(next_cursor, 0), index = 0 }
            end
            return values[1], { version = 1, source = copy_value(source_cursor, 0),
                next_source = copy_value(next_cursor, 0), index = 2 }
        end
        source_cursor = copy_value(next_cursor, 0)
    end
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a flat_map source")
    replay.reject("opening a flat_map source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "flat_map source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "flat_map source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown flat_map source option: " .. tostring(key))
    end
    local map, map_id = options.map, options.map_id
    assert(type(map) == "function" and type(map_id) == "string" and map_id ~= "",
        "flat_map source requires a map function and a nonempty map_id")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "",
        "flat_map source fingerprint must be a nonempty string")
    return setmetatable({ _source = source, _map = map,
        _identity = "flat-map-v1:" .. map_id .. ":" .. identity, _closed = false }, metatable)
end
