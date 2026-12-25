-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local identify = require("snowmoon.data.fingerprint")
local replay = require("snowmoon.core.replay")

local methods = {}
local metatable = { __index = methods }

local function seek(source, offset)
    if source._offset ~= offset then
        assert(source._file:seek("set", offset))
        source._offset = offset
    end
end

function methods:fingerprint()
    assert(self._file, "line source is closed")
    return self._identity
end

function methods:initial_cursor()
    return 0
end

function methods:validate_cursor(offset)
    assert(self._file, "line source is closed")
    assert(type(offset) == "number" and offset >= 0 and offset <= self._size and offset % 1 == 0,
        "invalid line source byte offset")
    if offset > 0 and offset < self._size then
        seek(self, offset - 1)
        local previous = self._file:read(1)
        self._offset = nil
        assert(previous == "\n", "line source byte offset is not a record boundary")
    end
end

function methods:read(offset)
    assert(self._file, "line source is closed")
    while true do
        if offset == self._size then return nil end
        seek(self, offset)
        local line, message = self._file:read("*l")
        self._offset = nil
        assert(line ~= nil, message or "line source changed while reading")
        if self._strip_cr and line:sub(-1) == "\r" then line = line:sub(1, -2) end
        assert(self._max_line_bytes == nil or #line <= self._max_line_bytes,
            "line source line exceeds max_line_bytes")
        local next_offset = assert(self._file:seek())
        assert(next_offset > offset and next_offset <= self._size, "line source changed while reading")
        if (not self._skip_blank or line ~= "")
            and (self._comment == nil or line:sub(1, 1) ~= self._comment) then
            self._offset = next_offset
            return line, next_offset
        end
        offset = next_offset
    end
end

function methods:close()
    if self._file then
        local file = self._file
        self._file, self._offset = nil, nil
        assert(file:close())
    end
end

return function(path, options)
    capture.require_eager("opening a line source")
    replay.reject("opening a line source")
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true), "expected a line source path")
    if options == nil then options = {} end
    assert(type(options) == "table", "line source options must be a table")
    for key in next, options do
        assert(key == "fingerprint" or key == "skip_blank" or key == "max_line_bytes" or key == "strip_cr"
            or key == "comment", "unknown line source option: " .. tostring(key))
    end
    local identity = options.fingerprint
    assert(identity == nil or (type(identity) == "string" and identity ~= ""), "line source fingerprint must be nonempty")
    assert(options.skip_blank == nil or type(options.skip_blank) == "boolean", "line source skip_blank must be a boolean")
    local skip_blank = options.skip_blank == true
    assert(options.strip_cr == nil or type(options.strip_cr) == "boolean",
        "line source strip_cr must be a boolean")
    local strip_cr = options.strip_cr == true
    local comment = options.comment
    if comment ~= nil then
        assert(type(comment) == "string" and #comment == 1 and comment ~= "\n" and comment ~= "\r"
            and comment ~= "\0", "line source comment must be a single non-newline character")
    end
    local max_line_bytes = options.max_line_bytes
    if max_line_bytes ~= nil then
        assert(type(max_line_bytes) == "number" and max_line_bytes >= 1 and max_line_bytes < 2^53
            and max_line_bytes % 1 == 0, "line source max_line_bytes must be a positive exact integer")
    end
    local file = assert(io.open(path, "rb"))
    local ok, size, fingerprint = pcall(function()
        local length = assert(file:seek("end"))
        assert(length >= 0 and length < 2^53, "line source size exceeds exact integer range")
        assert(file:seek("set", 0))
        local prefix = "lines-v1:" .. (skip_blank and "skip_blank=1:" or "")
            .. (max_line_bytes and ("max_line_bytes=" .. (("%.0f"):format(max_line_bytes)) .. ":") or "")
            .. (strip_cr and "strip_cr=1:" or "")
            .. (comment and ("comment=" .. string.byte(comment) .. ":") or "")
        if identity then return length, prefix .. ("external:%d:%s"):format(length, identity) end
        local digest = identify(function()
            local chunk, message = file:read(65536)
            if message then error(message, 0) end
            return chunk
        end)
        assert(file:seek() == length, "line source changed during fingerprinting")
        assert(file:seek("set", 0))
        return length, prefix .. "polynomial-257-65599:" .. digest
    end)
    if not ok then
        file:close()
        error(size, 0)
    end
    return setmetatable({ _file = file, _offset = 0, _size = size, _identity = fingerprint,
        _skip_blank = skip_blank, _max_line_bytes = max_line_bytes, _strip_cr = strip_cr,
        _comment = comment }, metatable)
end
