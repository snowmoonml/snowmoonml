-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local modulus = 2147483647
local methods = {}
local fields = { capacity = true, seed = true }
local cursor_fields = { version = true, source_cursor = true, buffer = true, exhausted = true, state = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "shuffle source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "shuffle source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "shuffle source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid shuffle source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "shuffle source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "shuffle source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid shuffle source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown shuffle source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported shuffle source cursor version")
    assert(type(cursor.exhausted) == "boolean", "invalid shuffle source cursor exhausted flag")
    local state = cursor.state
    assert(type(state) == "number" and state >= 1 and state < modulus and state % 1 == 0,
        "invalid shuffle source cursor state")
    assert(type(cursor.buffer) == "table" and not getmetatable(cursor.buffer),
        "invalid shuffle source cursor buffer")
    local count = 0
    for key in pairs(cursor.buffer) do
        assert(type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0,
            "invalid shuffle source cursor buffer key")
        count = count + 1
    end
    assert(count <= self._capacity, "shuffle source cursor buffer exceeds capacity")
    for index = 1, count do
        assert(cursor.buffer[index] ~= nil, "shuffle source cursor buffer must be a dense array")
    end
    copy_value(cursor.buffer, 0)
    copy_value(cursor.source_cursor, 0)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(copy_value(cursor.source_cursor, 0))
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, source_cursor = self._source:initial_cursor(), buffer = {},
        exhausted = false, state = self._seed }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local source_cursor = copy_value(cursor.source_cursor, 0)
    local buffer = copy_value(cursor.buffer, 0)
    local exhausted, state = cursor.exhausted, cursor.state
    while #buffer < self._capacity and not exhausted do
        local item, next_cursor = self._source:read(copy_value(source_cursor, 0))
        if item == nil then
            exhausted = true
        else
            buffer[#buffer + 1] = copy_value(item, 0)
            source_cursor = copy_value(next_cursor, 0)
        end
    end
    if #buffer == 0 then return nil end
    state = (state * 48271) % modulus
    local index = math.floor((state / modulus) * #buffer) + 1
    local record = table.remove(buffer, index)
    return record, { version = 1, source_cursor = source_cursor, buffer = buffer,
        exhausted = exhausted, state = state }
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a shuffled source")
    replay.reject("opening a shuffled source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "shuffle source must implement fingerprint(), initial_cursor(), and read(cursor)")
    if options == nil then options = {} end
    assert(type(options) == "table", "shuffle source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown shuffle source option: " .. tostring(key))
    end
    local capacity = options.capacity == nil and 1024 or integer(options.capacity, "capacity", 1)
    local seed = options.seed == nil and 1 or integer(options.seed, "seed", 1)
    assert(seed < modulus, "shuffle source seed must be an integer between 1 and " .. (modulus - 1))
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "shuffle source fingerprint must be a nonempty string")
    return setmetatable({ _source = source, _capacity = capacity, _seed = seed,
        _identity = "shuffle-v1:capacity=" .. capacity .. ":seed=" .. seed .. ":" .. identity,
        _closed = false }, metatable)
end
