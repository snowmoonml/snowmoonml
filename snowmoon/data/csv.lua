-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local lines = require("snowmoon.data.lines")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true, delimiter = true, quote = true, header = true, skip_blank = true,
    max_line_bytes = true, max_columns = true, trim_whitespace = true, comment = true, skip_rows = true,
    columns = true, types = true }
local metatable = { __index = methods }

local function parse_line(line, delimiter, quote, offset, trim)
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
            if trim then raw = raw:match("^[ \t]*(.-)[ \t]*$") end
            fields[#fields + 1] = raw
            if not delimiter_at then return fields end
            index = delimiter_at + 1
            if index > length then fields[#fields + 1] = "" return fields end
        end
    end
end


local function read_record(source, cursor, delimiter, quote, skip_blank, max_columns, trim, comment)
    local raw_line, next_cursor = source:read(cursor)
    while raw_line ~= nil and ((skip_blank and raw_line == "")
        or (comment ~= nil and raw_line:sub(1, 1) == comment)) do
        cursor = next_cursor
        raw_line, next_cursor = source:read(cursor)
    end
    if raw_line == nil then return nil end
    local parts = {}
    while true do
        local carriage = raw_line:sub(-1) == "\r"
        local line = carriage and raw_line:sub(1, -2) or raw_line
        parts[#parts + 1] = line
        local combined = table.concat(parts, "\n")
        local ok, record = pcall(parse_line, combined, delimiter, quote, cursor, trim)
        if ok then
            if max_columns ~= nil and #record > max_columns then
                error(("CSV record at byte %d exceeds max_columns"):format(cursor), 0)
            end
            return record, next_cursor
        end
        local message = tostring(record)
        if not message:find("unterminated quoted CSV field", 1, true) then error(record, 0) end
        local following, following_cursor = source:read(next_cursor)
        if following == nil then error(record, 0) end
        if carriage then parts[#parts] = line .. "\r" end
        raw_line, next_cursor = following, following_cursor
    end
end

local function project_record(record, indices, cursor)
    local projected = {}
    for position, index in ipairs(indices) do
        local value = record[index]
        if value == nil then
            error(("CSV record at byte %d has fewer columns than selected"):format(cursor), 0)
        end
        projected[position] = value
    end
    return projected
end

local function resolve_columns(columns, header)
    local lookup, selected = {}, {}
    for index, name in ipairs(header) do
        assert(lookup[name] == nil, "CSV header contains duplicate column name: " .. name)
        lookup[name] = index
    end
    for index, name in ipairs(columns) do
        local source_index = lookup[name]
        assert(source_index ~= nil, "CSV column not found: " .. name)
        selected[index] = source_index
    end
    return selected
end

local function validate_columns(columns)
    assert(type(columns) == "table", "CSV source columns must be a non-empty dense array of strings")
    local count = #columns
    assert(count > 0, "CSV source columns must be a non-empty dense array of strings")
    local seen, names = {}, {}
    for key, name in pairs(columns) do
        assert(type(key) == "number" and key >= 1 and key <= count and key % 1 == 0,
            "CSV source columns must be a non-empty dense array of strings")
        assert(type(name) == "string" and name ~= "", "CSV source columns entries must be nonempty strings")
        assert(not seen[name], "CSV source columns must be unique")
        seen[name] = true
    end
    for index = 1, count do names[index] = columns[index] end
    return names
end

local allowed_types = { string = true, int32 = true, int64 = true, float32 = true, float64 = true, bool = true }

local function validate_types(types)
    assert(type(types) == "table" and not getmetatable(types),
        "CSV source types must be a non-empty table mapping column names to types")
    local count, names = 0, {}
    for name, kind in next, types do
        assert(type(name) == "string" and name ~= "",
            "CSV source types keys must be nonempty column names")
        assert(type(kind) == "string" and allowed_types[kind],
            "CSV source type for " .. name .. " must be string, int32, int64, float32, float64, or bool")
        names[#names + 1] = name
        count = count + 1
    end
    assert(count > 0, "CSV source types must be a non-empty table mapping column names to types")
    table.sort(names)
    local result = {}
    for _, name in ipairs(names) do result[name] = types[name] end
    return result
end

local function convert_value(raw, kind, cursor)
    if kind == "string" then return raw end
    if kind == "int32" or kind == "int64" then
        assert(raw:match("^[+-]?%d+$") ~= nil,
            ("invalid CSV %s value at byte %d"):format(kind, cursor))
        local value = assert(tonumber(raw))
        assert(value == math.floor(value) and math.abs(value) <= 9007199254740991,
            ("CSV %s value out of exact range at byte %d"):format(kind, cursor))
        if kind == "int32" then
            assert(value >= -2147483648 and value <= 2147483647,
                ("CSV int32 value out of range at byte %d"):format(cursor))
        end
        return value
    end
    if kind == "bool" then
        local lowered = raw:lower()
        assert(lowered == "true" or lowered == "false" or lowered == "1" or lowered == "0",
            ("invalid CSV bool value at byte %d"):format(cursor))
        return lowered == "true" or lowered == "1"
    end
    local value = tonumber(raw)
    assert(value ~= nil and value == value and math.abs(value) < math.huge,
        ("invalid CSV %s value at byte %d"):format(kind, cursor))
    if kind == "float32" then
        value = dtype.scalar(value)
        assert(value == value and math.abs(value) < math.huge,
            ("CSV float32 value out of range at byte %d"):format(cursor))
    end
    return value
end

local function convert_record(record, types, cursor)
    if types == nil then return record end
    local converted = {}
    for index = 1, #record do
        local kind = types[index]
        if kind then
            converted[index] = convert_value(record[index], kind, cursor)
        else
            converted[index] = record[index]
        end
    end
    return converted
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
    local offset = self._start
    while offset < cursor do
        local _, next_offset = read_record(self._lines, offset, self._delimiter, self._quote, self._skip_blank, self._max_columns,
            self._trim_whitespace, self._comment)
        assert(next_offset ~= nil, "invalid CSV cursor byte offset")
        assert(next_offset <= cursor, "CSV cursor is not a record boundary")
        offset = next_offset
    end
    assert(offset == cursor, "CSV cursor is not a record boundary")
end

function methods:read(cursor)
    assert_open(self)
    assert(cursor >= self._start, "CSV cursor precedes the header record")
    local record, next_cursor = read_record(self._lines, cursor, self._delimiter, self._quote, self._skip_blank,
        self._max_columns, self._trim_whitespace, self._comment)
    if record ~= nil and self._column_indices ~= nil then
        record = project_record(record, self._column_indices, cursor)
    end
    if record ~= nil and self._value_types ~= nil then
        record = convert_record(record, self._value_types, cursor)
    end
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
    assert(options.skip_blank == nil or type(options.skip_blank) == "boolean",
        "CSV source skip_blank must be a boolean")
    local header, skip_blank = options.header == true, options.skip_blank == true
    local columns = options.columns ~= nil and validate_columns(options.columns) or nil
    if columns ~= nil and not header then
        error("CSV source columns requires header=true", 2)
    end
    local types = options.types ~= nil and validate_types(options.types) or nil
    if types ~= nil and not header then
        error("CSV source types requires header=true", 2)
    end
    assert(options.trim_whitespace == nil or type(options.trim_whitespace) == "boolean",
        "CSV source trim_whitespace must be a boolean")
    local trim_whitespace = options.trim_whitespace == true
    local comment = options.comment
    if comment ~= nil then
        assert(type(comment) == "string" and #comment == 1 and comment ~= "\n" and comment ~= "\r"
            and comment ~= "\0", "CSV source comment must be a single non-newline character")
    end
    local max_line_bytes = options.max_line_bytes
    if max_line_bytes ~= nil then
        assert(type(max_line_bytes) == "number" and max_line_bytes >= 1 and max_line_bytes < 2^53
            and max_line_bytes % 1 == 0, "CSV source max_line_bytes must be a positive exact integer")
    end
    local max_columns = options.max_columns
    if max_columns ~= nil then
        assert(type(max_columns) == "number" and max_columns >= 1 and max_columns < 2^53
            and max_columns % 1 == 0, "CSV source max_columns must be a positive exact integer")
    end
    local skip_rows = options.skip_rows
    if skip_rows == nil then skip_rows = 0 end
    assert(type(skip_rows) == "number" and skip_rows >= 0 and skip_rows < 2^53
        and skip_rows % 1 == 0, "CSV source skip_rows must be a non-negative exact integer")
    local source = lines(path, { fingerprint = options.fingerprint, max_line_bytes = max_line_bytes })
    local start_offset, header_record, column_indices, value_types = 0, nil, nil, nil
    local ok, failure = pcall(function()
        for _ = 1, skip_rows do
            local record, next_offset
            ok, record, next_offset = pcall(read_record, source, start_offset, delimiter, quote, skip_blank,
                max_columns, trim_whitespace, comment)
            if not ok then error(record, 0) end
            if record == nil then error("CSV skip_rows exceeds available records", 0) end
            start_offset = next_offset
        end
        if header then
            local record, next_offset
            ok, record, next_offset = pcall(read_record, source, start_offset, delimiter, quote, skip_blank,
                max_columns, trim_whitespace, comment)
            if not ok then error(record, 0) end
            if record == nil then error("CSV header is missing", 0) end
            header_record, start_offset = record, next_offset
        end
        if types ~= nil then
            local present = {}
            for _, name in ipairs(header_record) do present[name] = true end
            for name in pairs(types) do
                assert(present[name], "CSV source types references unknown column: " .. name)
            end
        end
        if columns ~= nil then
            column_indices = resolve_columns(columns, header_record)
            local selected = {}
            for index, source_index in ipairs(column_indices) do selected[index] = header_record[source_index] end
            header_record = selected
        end
        if types ~= nil then
            value_types = {}
            for index, name in ipairs(header_record) do value_types[index] = types[name] end
        end
    end)
    if not ok then source:close() error(failure, 0) end
    local prefix = "csv-v1:" .. (skip_rows > 0 and ("skip_rows=" .. ("%.0f"):format(skip_rows) .. ":") or "")
        .. (skip_blank and "skip_blank=1:" or "")
        .. (max_line_bytes and ("max_line_bytes=" .. ("%.0f"):format(max_line_bytes) .. ":") or "")
        .. (max_columns and ("max_columns=" .. ("%.0f"):format(max_columns) .. ":") or "")
        .. (trim_whitespace and "trim_whitespace=1:" or "")
        .. (comment and ("comment=" .. string.byte(comment) .. ":") or "")
    local columns_prefix = ""
    if columns ~= nil then
        local parts = { ("columns=%.0f:"):format(#columns) }
        for _, name in ipairs(columns) do parts[#parts + 1] = ("%d:%s"):format(#name, name) end
        columns_prefix = table.concat(parts, "") .. ":"
    end
    local types_prefix = ""
    if types ~= nil then
        local names = {}
        for name in pairs(types) do names[#names + 1] = name end
        table.sort(names)
        local parts = { ("types=%.0f:"):format(#names) }
        for _, name in ipairs(names) do
            local kind = types[name]
            parts[#parts + 1] = ("%d:%s%d:%s"):format(#name, name, #kind, kind)
        end
        types_prefix = table.concat(parts, "") .. ":"
    end
    local identity = prefix .. columns_prefix .. types_prefix
        .. ("delimiter=%d:quote=%d:header=%d:%s"):format(
            string.byte(delimiter), string.byte(quote), header and 1 or 0, source:fingerprint())
    return setmetatable({ _lines = source, _delimiter = delimiter, _quote = quote,
        _header = header_record, _start = start_offset, _skip_blank = skip_blank,
        _max_columns = max_columns, _trim_whitespace = trim_whitespace, _comment = comment,
        _column_indices = column_indices, _value_types = value_types, _identity = identity }, metatable)
end
