-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { offset = true, limit = true }
local cursor_fields = { version = true, source = true, skipped = true, emitted = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "slice source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "slice source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "slice source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid slice source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "slice source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "slice source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid slice source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown slice source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported slice source cursor version")
    integer(cursor.skipped, "cursor skipped", 0)
    integer(cursor.emitted, "cursor emitted", 0)
    assert(cursor.skipped <= self._offset, "slice source cursor skipped exceeds offset")
    if self._limit then
        assert(cursor.emitted <= self._limit, "slice source cursor emitted exceeds limit")
    end
    assert(cursor.emitted == 0 or cursor.skipped == self._offset,
        "slice source cursor skipped/emitted ordering is invalid")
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
    return { version = 1, source = copy_value(self._source:initial_cursor(), 0), skipped = 0, emitted = 0 }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local inner = copy_value(cursor.source, 0)
    local skipped, emitted = cursor.skipped, cursor.emitted
    if self._limit and emitted >= self._limit then return nil end
    while skipped < self._offset do
        local record, next_cursor = self._source:read(copy_value(inner, 0))
        if record == nil then return nil end
        inner, skipped = next_cursor, skipped + 1
    end
    local record, next_cursor = self._source:read(copy_value(inner, 0))
    if record == nil then return nil end
    return record, { version = 1, source = next_cursor, skipped = skipped, emitted = emitted + 1 }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a sliced source")
    replay.reject("opening a sliced source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "slice source must implement fingerprint(), initial_cursor(), and read(cursor)")
    if options == nil then options = {} end
    assert(type(options) == "table", "slice source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown slice source option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or integer(options.offset, "offset", 0)
    local limit = options.limit == nil and math.huge or integer(options.limit, "limit", 0)
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "slice source fingerprint must be a nonempty string")
    local limit_label = limit == math.huge and "all" or tostring(limit)
    return setmetatable({ _source = source, _offset = offset, _limit = limit == math.huge and nil or limit,
        _identity = "slice-v1:offset=" .. offset .. ":limit=" .. limit_label .. ":" .. identity,
        _closed = false }, metatable)
end
