-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local json = require("snowmoon.core.json")
local lines = require("snowmoon.data.lines")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true, max_depth = true, skip_blank = true, max_line_bytes = true,
    comment = true, strip_cr = true }
local metatable = { __index = methods }

local function assert_open(self)
    assert(self._lines, "JSONL source is closed")
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return self._lines:initial_cursor()
end

function methods:validate_cursor(cursor)
    assert_open(self)
    return self._lines:validate_cursor(cursor)
end

function methods:read(cursor)
    assert_open(self)
    local line, next_cursor = self._lines:read(cursor)
    if line == nil then return nil end
    local ok, decoded = pcall(json.decode, line, { max_depth = self._max_depth })
    if not ok then
        error(("invalid JSONL record at byte %d: %s"):format(cursor, tostring(decoded)), 0)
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
    local source = lines(path, { fingerprint = options.fingerprint, skip_blank = skip_blank,
        max_line_bytes = max_line_bytes, comment = comment, strip_cr = strip_cr })
    local identity = "jsonl-v1:max_depth=" .. ("%.0f"):format(max_depth)
        .. (skip_blank and ":skip_blank=1" or "")
        .. (max_line_bytes and (":max_line_bytes=" .. ("%.0f"):format(max_line_bytes)) or "")
        .. (comment and (":comment=" .. string.byte(comment)) or "")
        .. (strip_cr and ":strip_cr=1" or "")
        .. ":" .. source:fingerprint()
    return setmetatable({ _lines = source, _max_depth = max_depth, _identity = identity }, metatable)
end
