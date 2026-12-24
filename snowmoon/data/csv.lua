-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local lines = require("snowmoon.data.lines")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true, delimiter = true, quote = true, header = true }
local metatable = { __index = methods }

local function parse_line(line, delimiter, quote, offset)
    local fields = {}
    local index, length = 1, #line
    while true do
        if line:sub(index, index) == quote then
            index = index + 1
            local parts = {}
            while true do
                local closing = line:find(quote, index, true)
                if not closing then
                    error(("unterminated quoted CSV field at byte %d"):format(offset), 0)
                end
                parts[#parts + 1] = line:sub(index, closing - 1)
                if line:sub(closing + 1, closing + 1) == quote then
                    parts[#parts + 1] = quote
                    index = closing + 2
                else
                    index = closing + 1
                    if index <= length and line:sub(index, index) ~= delimiter then
                        error(("unexpected character after quoted CSV field at byte %d"):format(offset), 0)
                    end
                    break
                end
            end
            fields[#fields + 1] = table.concat(parts)
            if index > length then return fields end
            index = index + 1
            if index > length then fields[#fields + 1] = "" return fields end
        else
            local delimiter_at = line:find(delimiter, index, true)
            local raw = delimiter_at and line:sub(index, delimiter_at - 1) or line:sub(index)
            if raw:find(quote, 1, true) then
                error(("quote inside unquoted CSV field at byte %d"):format(offset), 0)
            end
            fields[#fields + 1] = raw
            if not delimiter_at then return fields end
            index = delimiter_at + 1
            if index > length then fields[#fields + 1] = "" return fields end
        end
    end
end

local function assert_open(self)
    assert(self._lines, "CSV source is closed")
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return self._start
end

function methods:validate_cursor(cursor)
    assert_open(self)
    self._lines:validate_cursor(cursor)
    assert(cursor >= self._start, "CSV cursor precedes the header record")
end

function methods:read(cursor)
    assert_open(self)
    assert(cursor >= self._start, "CSV cursor precedes the header record")
    local line, next_cursor = self._lines:read(cursor)
    if line == nil then return nil end
    if line:sub(-1) == "\r" then line = line:sub(1, -2) end
    local record = parse_line(line, self._delimiter, self._quote, cursor)
    return record, next_cursor
end

function methods:header()
    assert_open(self)
    if not self._header then return nil end
    local copy = {}
    for index, value in ipairs(self._header) do copy[index] = value end
    return copy
end

function methods:close()
    if self._lines then
        local source = self._lines
        self._lines = nil
        source:close()
    end
end

return function(path, options)
    capture.require_eager("opening a CSV source")
    replay.reject("opening a CSV source")
    if options == nil then options = {} end
    assert(type(options) == "table", "CSV source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown CSV source option: " .. tostring(key))
    end
    local delimiter = options.delimiter == nil and "," or options.delimiter
    local quote = options.quote == nil and '"' or options.quote
    for name, value in pairs({ delimiter = delimiter, quote = quote }) do
        assert(type(value) == "string" and #value == 1 and value ~= "\n" and value ~= "\r" and value ~= "\0",
            "CSV source " .. name .. " must be a single non-newline character")
    end
    assert(delimiter ~= quote, "CSV source delimiter and quote must differ")
    assert(options.header == nil or type(options.header) == "boolean", "CSV source header must be a boolean")
    local header = options.header == true
    local source = lines(path, { fingerprint = options.fingerprint })
    local start_offset, header_record = 0, nil
    if header then
        local ok, line, next_offset = pcall(source.read, source, 0)
        if not ok then source:close() error(line, 0) end
        if line == nil then source:close() error("CSV header is missing", 0) end
        if line:sub(-1) == "\r" then line = line:sub(1, -2) end
        local parsed
        ok, parsed = pcall(parse_line, line, delimiter, quote, 0)
        if not ok then source:close() error(parsed, 0) end
        header_record, start_offset = parsed, next_offset
    end
    local identity = ("csv-v1:delimiter=%d:quote=%d:header=%d:%s"):format(
        string.byte(delimiter), string.byte(quote), header and 1 or 0, source:fingerprint())
    return setmetatable({ _lines = source, _delimiter = delimiter, _quote = quote,
        _header = header_record, _start = start_offset, _identity = identity }, metatable)
end
