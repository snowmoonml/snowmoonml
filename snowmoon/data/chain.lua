-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local cursor_fields = { version = true, index = true, source = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "chain source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "chain source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "chain source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid chain source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "chain source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "chain source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid chain source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown chain source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported chain source cursor version")
    integer(cursor.index, "cursor index", 1)
    assert(cursor.index <= #self._sources, "chain source cursor index is out of range")
    copy_value(cursor.source, 0)
    local source = self._sources[cursor.index]
    if type(source.validate_cursor) == "function" then
        source:validate_cursor(copy_value(cursor.source, 0))
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, index = 1, source = copy_value(self._sources[1]:initial_cursor(), 0) }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local index = cursor.index
    local inner = copy_value(cursor.source, 0)
    while index <= #self._sources do
        local record, next_cursor = self._sources[index]:read(copy_value(inner, 0))
        if record ~= nil then
            return record, { version = 1, index = index, source = next_cursor }
        end
        index = index + 1
        if index > #self._sources then return nil end
        inner = copy_value(self._sources[index]:initial_cursor(), 0)
    end
    return nil
end

function methods:close()
    if self._closed then return end
    self._closed = true
    for _, source in ipairs(self._sources) do
        if type(source.close) == "function" then source:close() end
    end
end

return function(...)
    capture.require_eager("opening a chained source")
    replay.reject("opening a chained source")
    local sources = { ... }
    if #sources == 1 and type(sources[1]) == "table"
        and type(sources[1].fingerprint) ~= "function" then
        sources = sources[1]
    end
    assert(type(sources) == "table" and #sources >= 1, "chain source requires at least one source")
    local copy, identities, count = {}, {}, 0
    for index, source in ipairs(sources) do
        assert(type(source) == "table" and type(source.fingerprint) == "function"
            and type(source.initial_cursor) == "function" and type(source.read) == "function",
            "chain source entries must implement fingerprint(), initial_cursor(), and read(cursor)")
        local identity = source:fingerprint()
        assert(type(identity) == "string" and identity ~= "", "chain source fingerprint must be a nonempty string")
        copy[index] = source
        identities[index] = identity
        count = index
    end
    assert(count == #sources, "chain sources must be a dense array")
    return setmetatable({ _sources = copy,
        _identity = "chain-v1:" .. #copy .. ":" .. table.concat(identities, "|"), _closed = false }, metatable)
end
