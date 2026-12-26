-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local cursor_fields = { version = true, next_index = true, source = true, source_position = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "select source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "select source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "select source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid select source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "select source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "select source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid select source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown select source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported select source cursor version")
    integer(cursor.next_index, "cursor next_index", 1)
    assert(cursor.next_index <= #self._indices + 1, "select source cursor next_index exceeds selection")
    integer(cursor.source_position, "cursor source_position", 1)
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
    return { version = 1, next_index = 1, source = copy_value(self._source:initial_cursor(), 0), source_position = 1 }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local index = cursor.next_index
    if index > #self._indices then return nil end
    local target = self._indices[index]
    local inner, position = copy_value(cursor.source, 0), cursor.source_position
    if position > target then
        inner, position = copy_value(self._source:initial_cursor(), 0), 1
    end
    while position < target do
        local record, next_cursor = self._source:read(copy_value(inner, 0))
        if record == nil then
            error("select source index " .. tostring(target) .. " exceeds source length", 0)
        end
        inner, position = copy_value(next_cursor, 0), position + 1
    end
    local record, next_cursor = self._source:read(copy_value(inner, 0))
    if record == nil then
        error("select source index " .. tostring(target) .. " exceeds source length", 0)
    end
    return record, { version = 1, next_index = index + 1, source = next_cursor, source_position = target + 1 }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a selected source")
    replay.reject("opening a selected source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "select source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "select source options must be a table")
    for key in pairs(options) do
        assert(key == "indices", "unknown select source option: " .. tostring(key))
    end
    assert(type(options.indices) == "table", "select source indices must be a dense integer array")
    local indices = {}
    for key in pairs(options.indices) do
        assert(type(key) == "number" and key >= 1 and key <= #options.indices and key % 1 == 0,
            "select source indices must be a dense integer array")
    end
    local count = #options.indices
    for index = 1, count do
        indices[index] = integer(options.indices[index], "indices[" .. index .. "]", 1)
    end
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "select source fingerprint must be a nonempty string")
    local parts = {}
    for index = 1, count do parts[index] = tostring(indices[index]) end
    return setmetatable({ _source = source, _indices = indices,
        _identity = "select-v1:indices=" .. table.concat(parts, ",") .. ":" .. identity,
        _closed = false }, metatable)
end
