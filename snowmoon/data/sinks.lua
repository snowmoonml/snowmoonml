-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local function validate_source(source, name)
    assert(type(source) == "table" and type(source.initial_cursor) == "function" and type(source.read) == "function",
        name .. " source must implement initial_cursor() and read(cursor)")
end

local sinks = {}

function sinks.collect(source)
    capture.require_eager("collecting a source")
    replay.reject("collecting a source")
    validate_source(source, "collect")
    local result, cursor = {}, source:initial_cursor()
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        result[#result + 1] = value
        cursor = next_cursor
    end
    return result
end

function sinks.count(source)
    capture.require_eager("counting a source")
    replay.reject("counting a source")
    validate_source(source, "count")
    local count, cursor = 0, source:initial_cursor()
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        count = count + 1
        cursor = next_cursor
    end
    return count
end

function sinks.first(source)
    capture.require_eager("reading the first source record")
    replay.reject("reading the first source record")
    validate_source(source, "first")
    local value = source:read(source:initial_cursor())
    return value
end

function sinks.each(source, visitor)
    capture.require_eager("iterating a source")
    replay.reject("iterating a source")
    validate_source(source, "each")
    assert(type(visitor) == "function", "each visitor must be a function")
    local cursor, count = source:initial_cursor(), 0
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        count = count + 1
        visitor(value, count)
        cursor = next_cursor
    end
    return count
end

function sinks.reduce(source, options)
    capture.require_eager("reducing a source")
    replay.reject("reducing a source")
    validate_source(source, "reduce")
    assert(type(options) == "table", "reduce source options must be a table")
    for key in pairs(options) do
        assert(key == "reducer" or key == "initial", "unknown reduce source option: " .. tostring(key))
    end
    assert(type(options.reducer) == "function", "reduce source requires a reducer function")
    local accumulator, cursor, count = options.initial, source:initial_cursor(), 0
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        count = count + 1
        accumulator = options.reducer(accumulator, value, count)
        cursor = next_cursor
    end
    return accumulator
end

return sinks
