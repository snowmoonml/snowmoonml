-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { drop_id = true, predicate = true }
local cursor_fields = { version = true, dropping = true, source = true }
local metatable = { __index = methods }

local function copy_value(value, depth)
    assert(depth <= 29, "drop_while source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "drop_while source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid drop_while source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "drop_while source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "drop_while source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid drop_while source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown drop_while source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported drop_while source cursor version")
    assert(type(cursor.dropping) == "boolean", "drop_while source cursor dropping must be a boolean")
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
    return { version = 1, dropping = true, source = copy_value(self._source:initial_cursor(), 0) }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local dropping = cursor.dropping
    local inner = copy_value(cursor.source, 0)
    while true do
        local record, next_cursor = self._source:read(copy_value(inner, 0))
        if record == nil then return nil end
        if not dropping then
            return record, { version = 1, dropping = false, source = next_cursor }
        end
        local drop = self._predicate(record)
        assert(type(drop) == "boolean", "drop_while source predicate must return a boolean")
        if not drop then
            return record, { version = 1, dropping = false, source = next_cursor }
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
    capture.require_eager("opening a drop_while source")
    replay.reject("opening a drop_while source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "drop_while source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "drop_while source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown drop_while source option: " .. tostring(key))
    end
    local drop_id, predicate = options.drop_id, options.predicate
    assert(type(predicate) == "function" and type(drop_id) == "string" and drop_id ~= "",
        "drop_while source requires a predicate function and a nonempty drop_id")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "drop_while source fingerprint must be a nonempty string")
    return setmetatable({
        _source = source, _predicate = predicate, _drop_id = drop_id,
        _identity = "drop-while-v1:" .. drop_id .. ":" .. identity, _closed = false,
    }, metatable)
end
