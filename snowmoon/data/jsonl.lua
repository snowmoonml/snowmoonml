-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local json = require("snowmoon.core.json")
local lines = require("snowmoon.data.lines")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true, max_depth = true, skip_blank = true, max_line_bytes = true,
    comment = true, strip_cr = true, skip_rows = true, fields = true }
local metatable = { __index = methods }

local function assert_open(self)
    assert(self._lines, "JSONL source is closed")
end

local function validate_fields(values)
    assert(type(values) == "table", "JSONL source fields must be a non-empty dense array of strings")
    local count = #values
    assert(count > 0, "JSONL source fields must be a non-empty dense array of strings")
    local seen, fields = {}, {}
    for key, name in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key <= count and key % 1 == 0,
            "JSONL source fields must be a non-empty dense array of strings")
        assert(type(name) == "string" and name ~= "", "JSONL source fields entries must be nonempty strings")
        assert(not seen[name], "JSONL source fields must be unique")
        seen[name] = true
    end
    for index = 1, count do
        local path = values[index]
        local segments = {}
        for segment in (path .. "."):gmatch("([^.]*)%.") do
            assert(segment ~= "", "JSONL source fields entries must not contain empty path segments")
            segments[#segments + 1] = segment
        end
        for _, existing in ipairs(fields) do
            local minimum = math.min(#existing.segments, #segments)
            local prefix = true
            for part = 1, minimum do
                if existing.segments[part] ~= segments[part] then prefix = false break end
            end
            assert(not prefix, "JSONL source fields paths conflict")
        end
        fields[index] = { path = path, segments = segments }
    end
    return fields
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
    assert(cursor >= self._start, "JSONL cursor precedes skipped rows")
end

function methods:read(cursor)
    assert_open(self)
    assert(cursor >= self._start, "JSONL cursor precedes skipped rows")
    local line, next_cursor = self._lines:read(cursor)
    if line == nil then return nil end
    local ok, decoded = pcall(json.decode, line, { max_depth = self._max_depth })
    if not ok then
        error(("invalid JSONL record at byte %d: %s"):format(cursor, tostring(decoded)), 0)
    end
    if self._fields ~= nil then
        assert(getmetatable(decoded) == json.object,
            ("JSONL fields projection requires a JSON object record at byte %d"):format(cursor))
        local projected = setmetatable({}, json.object)
        for _, field in ipairs(self._fields) do
            local current = decoded
            for index = 1, #field.segments - 1 do
                assert(getmetatable(current) == json.object,
                    ("JSONL record at byte %d projected field path is not an object: %s")
                        :format(cursor, field.path))
                local next_value = current[field.segments[index]]
                assert(next_value ~= nil,
                    ("JSONL record at byte %d is missing projected field: %s"):format(cursor, field.path))
                assert(getmetatable(next_value) == json.object,
                    ("JSONL record at byte %d projected field path is not an object: %s")
                        :format(cursor, field.path))
                current = next_value
            end
            local leaf = field.segments[#field.segments]
            assert(getmetatable(current) == json.object,
                ("JSONL record at byte %d projected field path is not an object: %s")
                    :format(cursor, field.path))
            local value = current[leaf]
            assert(value ~= nil,
                ("JSONL record at byte %d is missing projected field: %s"):format(cursor, field.path))
            local target = projected
            for index = 1, #field.segments - 1 do
                local segment = field.segments[index]
                if target[segment] == nil then
                    target[segment] = setmetatable({}, json.object)
                end
                target = target[segment]
            end
            target[leaf] = value
        end
        decoded = projected
    end
    return decoded, next_cursor
end

function methods:close()
    if self._lines then
        local source = self._lines
        self._lines = nil
        source:close()
    end
end

return function(path, options)
    capture.require_eager("opening a JSONL source")
    replay.reject("opening a JSONL source")
    if options == nil then options = {} end
    assert(type(options) == "table", "JSONL source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown JSONL source option: " .. tostring(key))
    end
    local max_depth = options.max_depth == nil and 64 or options.max_depth
    assert(type(max_depth) == "number" and max_depth >= 1 and max_depth < 2^53 and max_depth % 1 == 0,
        "JSONL source max_depth must be a positive exact integer")
    assert(options.skip_blank == nil or type(options.skip_blank) == "boolean",
        "JSONL source skip_blank must be a boolean")
    assert(options.strip_cr == nil or type(options.strip_cr) == "boolean",
        "JSONL source strip_cr must be a boolean")
    local strip_cr = options.strip_cr == true
    local skip_blank = options.skip_blank == true
    local max_line_bytes = options.max_line_bytes
    if max_line_bytes ~= nil then
        assert(type(max_line_bytes) == "number" and max_line_bytes >= 1 and max_line_bytes < 2^53
            and max_line_bytes % 1 == 0, "JSONL source max_line_bytes must be a positive exact integer")
    end
    local comment = options.comment
    if comment ~= nil then
        assert(type(comment) == "string" and #comment == 1 and comment ~= "\n" and comment ~= "\r"
            and comment ~= "\0", "JSONL source comment must be a single non-newline character")
    end
    local skip_rows = options.skip_rows
    if skip_rows == nil then skip_rows = 0 end
    assert(type(skip_rows) == "number" and skip_rows >= 0 and skip_rows < 2^53 and skip_rows % 1 == 0,
        "JSONL source skip_rows must be a non-negative exact integer")
    local projected_fields = options.fields ~= nil and validate_fields(options.fields) or nil
    local source = lines(path, { fingerprint = options.fingerprint, skip_blank = skip_blank,
        max_line_bytes = max_line_bytes, comment = comment, strip_cr = strip_cr })
    local start = source:initial_cursor()
    local ok, failure = pcall(function()
        for _ = 1, skip_rows do
            local line, next_cursor = source:read(start)
            if line == nil then error("JSONL skip_rows exceeds available records", 0) end
            start = next_cursor
        end
    end)
    if not ok then source:close() error(failure, 0) end
    local fields_prefix = ""
    if projected_fields ~= nil then
        local parts = { (":fields=%.0f"):format(#projected_fields) }
        for _, field in ipairs(projected_fields) do
            parts[#parts + 1] = ("%d:%s"):format(#field.path, field.path)
        end
        fields_prefix = table.concat(parts, ":")
    end
    local identity = "jsonl-v1:max_depth=" .. ("%.0f"):format(max_depth)
        .. (skip_rows > 0 and (":skip_rows=" .. ("%.0f"):format(skip_rows)) or "")
        .. (skip_blank and ":skip_blank=1" or "")
        .. (max_line_bytes and (":max_line_bytes=" .. ("%.0f"):format(max_line_bytes)) or "")
        .. (comment and (":comment=" .. string.byte(comment)) or "")
        .. (strip_cr and ":strip_cr=1" or "")
        .. fields_prefix
        .. ":" .. source:fingerprint()
    return setmetatable({ _lines = source, _max_depth = max_depth, _start = start, _identity = identity,
        _fields = projected_fields }, metatable)
end
