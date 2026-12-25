-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local cursor_fields = { version = true, cursors = true }
local metatable = { __index = methods }

local function copy_value(value, depth)
    assert(depth <= 29, "zip source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "zip source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid zip source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "zip source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "zip source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid zip source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown zip source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported zip source cursor version")
    assert(type(cursor.cursors) == "table" and #cursor.cursors == #self._sources,
        "zip source cursor must have one cursor per source")
    for index, source in ipairs(self._sources) do
        local inner = copy_value(cursor.cursors[index], 0)
        if type(source.validate_cursor) == "function" then
            source:validate_cursor(copy_value(inner, 0))
        end
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    local cursors = {}
    for index, source in ipairs(self._sources) do
        cursors[index] = copy_value(source:initial_cursor(), 0)
    end
    return { version = 1, cursors = cursors }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local records, next_cursors = {}, {}
    for index, source in ipairs(self._sources) do
        local record, next_cursor = source:read(copy_value(cursor.cursors[index], 0))
        if record == nil then return nil end
        records[index] = record
        next_cursors[index] = next_cursor
    end
    return records, { version = 1, cursors = next_cursors }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    for _, source in ipairs(self._sources) do
        if type(source.close) == "function" then source:close() end
    end
end

return function(...)
    capture.require_eager("opening a zipped source")
    replay.reject("opening a zipped source")
    local sources = { ... }
    if #sources == 1 and type(sources[1]) == "table"
        and type(sources[1].fingerprint) ~= "function" then
        sources = sources[1]
    end
    assert(type(sources) == "table" and #sources >= 1, "zip source requires at least one source")
    local copy, identities, count = {}, {}, 0
    for index, source in ipairs(sources) do
        assert(type(source) == "table" and type(source.fingerprint) == "function"
            and type(source.initial_cursor) == "function" and type(source.read) == "function",
            "zip source entries must implement fingerprint(), initial_cursor(), and read(cursor)")
        local identity = source:fingerprint()
        assert(type(identity) == "string" and identity ~= "", "zip source fingerprint must be a nonempty string")
        copy[index] = source
        identities[index] = identity
        count = index
    end
    assert(count == #sources, "zip sources must be a dense array")
    return setmetatable({ _sources = copy,
        _identity = "zip-v1:" .. #copy .. ":" .. table.concat(identities, "|"), _closed = false }, metatable)
end
