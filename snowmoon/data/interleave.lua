-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local cursor_fields = { version = true, index = true, cursors = true, done = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "interleave source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "interleave source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "interleave source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid interleave source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "interleave source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function assert_open(self)
    assert(not self._closed, "interleave source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid interleave source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown interleave source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported interleave source cursor version")
    integer(cursor.index, "cursor index", 1)
    assert(cursor.index <= #self._sources, "interleave source cursor index is out of range")
    assert(type(cursor.cursors) == "table" and #cursor.cursors == #self._sources,
        "interleave source cursor must have one cursor per source")
    assert(type(cursor.done) == "table" and #cursor.done == #self._sources,
        "interleave source cursor must have one done flag per source")
    for index, source in ipairs(self._sources) do
        assert(type(cursor.done[index]) == "boolean", "interleave done flags must be booleans")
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
    local cursors, done = {}, {}
    for index, source in ipairs(self._sources) do
        cursors[index] = copy_value(source:initial_cursor(), 0)
        done[index] = false
    end
    return { version = 1, index = 1, cursors = cursors, done = done }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local index = cursor.index
    local cursors, done = cursor.cursors, cursor.done
    for _ = 1, #self._sources do
        if not done[index] then
            local record, next_cursor = self._sources[index]:read(copy_value(cursors[index], 0))
            if record ~= nil then
                local next_cursors = {}
                for position = 1, #cursors do next_cursors[position] = copy_value(cursors[position], 0) end
                next_cursors[index] = copy_value(next_cursor, 0)
                local next_index = index % #self._sources + 1
                return record, { version = 1, index = next_index, cursors = next_cursors,
                    done = copy_value(done, 0) }
            end
            done = copy_value(done, 0)
            done[index] = true
        end
        index = index % #self._sources + 1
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
    capture.require_eager("opening an interleaved source")
    replay.reject("opening an interleaved source")
    local sources = { ... }
    if #sources == 1 and type(sources[1]) == "table"
        and type(sources[1].fingerprint) ~= "function" then
        sources = sources[1]
    end
    assert(type(sources) == "table" and #sources >= 1, "interleave source requires at least one source")
    local copy, identities, count = {}, {}, 0
    for index, source in ipairs(sources) do
        assert(type(source) == "table" and type(source.fingerprint) == "function"
            and type(source.initial_cursor) == "function" and type(source.read) == "function",
            "interleave source entries must implement fingerprint(), initial_cursor(), and read(cursor)")
        local identity = source:fingerprint()
        assert(type(identity) == "string" and identity ~= "",
            "interleave source fingerprint must be a nonempty string")
        copy[index] = source
        identities[index] = identity
        count = index
    end
    assert(count == #sources, "interleave sources must be a dense array")
    return setmetatable({ _sources = copy,
        _identity = "interleave-v1:" .. #copy .. ":" .. table.concat(identities, "|"), _closed = false }, metatable)
end
