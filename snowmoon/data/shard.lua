-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { index = true, count = true }
local cursor_fields = { version = true, position = true, source = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "shard source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function assert_open(self)
    assert(not self._closed, "shard source is closed")
end

local function validate_cursor_fields(cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid shard cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown shard cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported shard cursor version")
    integer(cursor.position, "cursor position", 1)
    return cursor
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, position = 1, source = self._source:initial_cursor() }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    cursor = validate_cursor_fields(cursor)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(cursor.source)
    end
end

function methods:read(cursor)
    assert_open(self)
    cursor = validate_cursor_fields(cursor)
    local inner, position = cursor.source, cursor.position
    while true do
        local record, next_cursor = self._source:read(inner)
        if record == nil then return nil end
        if (position - 1) % self._count + 1 == self._index then
            return record, { version = 1, position = position + 1, source = next_cursor }
        end
        inner, position = next_cursor, position + 1
    end
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a sharded source")
    replay.reject("opening a sharded source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "shard source must implement fingerprint(), initial_cursor(), and read(cursor)")
    if options == nil then options = {} end
    assert(type(options) == "table", "shard source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown shard source option: " .. tostring(key))
    end
    local count = options.count == nil and 1 or integer(options.count, "count", 1)
    local index = options.index == nil and 1 or integer(options.index, "index", 1)
    assert(index <= count, "shard source index must be between 1 and count")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "shard source fingerprint must be a nonempty string")
    local wrapped = setmetatable({ _source = source, _identity = "shard-v1:index=" .. index .. ":count=" .. count .. ":"
        .. identity, _index = index, _count = count, _closed = false }, metatable)
    return wrapped
end
