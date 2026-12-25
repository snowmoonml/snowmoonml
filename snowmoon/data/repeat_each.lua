-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { times = true }
local cursor_fields = { version = true, source = true, next_source = true, remaining = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "repeat_each source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "repeat_each source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "repeat_each source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid repeat_each source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "repeat_each source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "repeat_each source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid repeat_each source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown repeat_each source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported repeat_each source cursor version")
    integer(cursor.remaining, "cursor remaining", 0)
    assert(cursor.remaining <= self._times - 1, "repeat_each source cursor remaining exceeds times")
    copy_value(cursor.source, 0)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(copy_value(cursor.source, 0))
    end
    if cursor.remaining > 0 then
        assert(cursor.next_source ~= nil, "repeat_each source cursor requires next_source while repeating")
        copy_value(cursor.next_source, 0)
        if type(self._source.validate_cursor) == "function" then
            self._source:validate_cursor(copy_value(cursor.next_source, 0))
        end
    else
        assert(cursor.next_source == nil, "repeat_each source cursor next_source must be absent when not repeating")
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, source = copy_value(self._source:initial_cursor(), 0), remaining = 0 }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    if cursor.remaining > 0 then
        local record, next_cursor = self._source:read(copy_value(cursor.source, 0))
        assert(record ~= nil, "repeat_each source changed between repeated reads")
        local remaining = cursor.remaining - 1
        if remaining == 0 then
            return record, { version = 1, source = copy_value(cursor.next_source, 0), remaining = 0 }
        end
        return record, { version = 1, source = copy_value(cursor.source, 0),
            next_source = copy_value(cursor.next_source, 0), remaining = remaining }
    end
    local record, next_cursor = self._source:read(copy_value(cursor.source, 0))
    if record == nil then return nil end
    if self._times == 1 then
        return record, { version = 1, source = copy_value(next_cursor, 0), remaining = 0 }
    end
    return record, { version = 1, source = copy_value(cursor.source, 0),
        next_source = copy_value(next_cursor, 0), remaining = self._times - 1 }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a repeated-each source")
    replay.reject("opening a repeated-each source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "repeat_each source must implement fingerprint(), initial_cursor(), and read(cursor)")
    if options == nil then options = {} end
    assert(type(options) == "table", "repeat_each source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown repeat_each source option: " .. tostring(key))
    end
    local times = options.times == nil and 1 or integer(options.times, "times", 1)
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "",
        "repeat_each source fingerprint must be a nonempty string")
    return setmetatable({ _source = source, _times = times,
        _identity = "repeat-each-v1:times=" .. times .. ":" .. identity, _closed = false }, metatable)
end
