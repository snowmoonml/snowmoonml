-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local gzip = require("snowmoon.data.gzip")
local identify = require("snowmoon.data.fingerprint")
local replay = require("snowmoon.core.replay")

local methods = {}
local metatable = { __index = methods }
local gzip_messages = {
    zlib = "gzip line source requires zlib (libz)",
    open = "cannot open gzip line source: ",
    truncated = "truncated gzip line source stream",
    read = "cannot read gzip line source",
    seek = "cannot seek gzip line source",
    closed = "gzip line source reader is closed",
}

local function seek(source, offset)
    if source._offset ~= offset then
        assert(source._file:seek("set", offset))
        source._offset = offset
    end
end

function methods:fingerprint()
    assert(self._file or self._gzip, "line source is closed")
    return self._identity
end

function methods:initial_cursor()
    return 0
end

function methods:validate_cursor(offset)
    assert(self._file or self._gzip, "line source is closed")
    assert(type(offset) == "number" and offset >= 0 and offset <= self._size and offset % 1 == 0,
        "invalid line source byte offset")
    if offset > 0 and offset < self._size then
        local previous
        if self._file then
            seek(self, offset - 1)
            previous = self._file:read(1)
            self._offset = nil
        else
            previous = self:byte_at(offset - 1)
        end
        assert(previous == "\n", "line source byte offset is not a record boundary")
    end
end

function methods:read(offset)
    assert(self._file or self._gzip, "line source is closed")
    while true do
        if offset == self._size then return nil end
        local line, message
        if self._file then
            seek(self, offset)
            line, message = self._file:read("*l")
            self._offset = nil
            assert(line ~= nil, message or "line source changed while reading")
        else
            line = self:read_gzip_line(offset)
            assert(line ~= nil, "line source changed while reading")
        end
        if self._strip_cr and line:sub(-1) == "\r" then line = line:sub(1, -2) end
        assert(self._max_line_bytes == nil or #line <= self._max_line_bytes,
            "line source line exceeds max_line_bytes")
        local next_offset
        if self._file then
            next_offset = assert(self._file:seek())
            assert(next_offset > offset and next_offset <= self._size, "line source changed while reading")
        else
            next_offset = self:last_next_offset()
            assert(next_offset > offset and next_offset <= self._size, "line source changed while reading")
        end
        if (not self._skip_blank or line ~= "")
            and (self._comment == nil or line:sub(1, 1) ~= self._comment) then
            if self._file then self._offset = next_offset end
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
    elseif self._gzip then
        local reader = self._gzip
        self._gzip = nil
        reader:close()
    end
end

local function validate_options(options)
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
    local prefix = (skip_blank and "skip_blank=1:" or "")
        .. (max_line_bytes and ("max_line_bytes=" .. (("%.0f"):format(max_line_bytes)) .. ":") or "")
        .. (strip_cr and "strip_cr=1:" or "")
        .. (comment and ("comment=" .. string.byte(comment) .. ":") or "")
    return identity, skip_blank, strip_cr, comment, max_line_bytes, prefix
end

local function open_plain(path, identity, skip_blank, strip_cr, comment, max_line_bytes, prefix)
    local file = assert(io.open(path, "rb"))
    local ok, size, fingerprint = pcall(function()
        local length = assert(file:seek("end"))
        assert(length >= 0 and length < 2^53, "line source size exceeds exact integer range")
        assert(file:seek("set", 0))
        local line_prefix = "lines-v1:" .. prefix
        if identity then return length, line_prefix .. ("external:%d:%s"):format(length, identity) end
        local digest = identify(function()
            local chunk, message = file:read(65536)
            if message then error(message, 0) end
            return chunk
        end)
        assert(file:seek() == length, "line source changed during fingerprinting")
        assert(file:seek("set", 0))
        return length, line_prefix .. "polynomial-257-65599:" .. digest
    end)
    if not ok then
        file:close()
        error(size, 0)
    end
    return setmetatable({ _file = file, _offset = 0, _size = size, _identity = fingerprint,
        _skip_blank = skip_blank, _max_line_bytes = max_line_bytes, _strip_cr = strip_cr,
        _comment = comment }, metatable)
end

local function gzip_set_offset(self, offset)
    local buffer_end = self._buffer_offset + #self._buffer
    if offset >= self._buffer_offset and offset <= buffer_end then
        if offset > self._buffer_offset then
            self._buffer = self._buffer:sub(offset - self._buffer_offset + 1)
            self._buffer_offset = offset
        end
        return
    end
    self._buffer, self._buffer_offset = "", offset
    local position = self._gzip:seek(offset)
    if position ~= offset then error(gzip_messages.seek, 0) end
    self._reader_pos = offset
end

local function gzip_byte_at(self, position)
    local buffer_end = self._buffer_offset + #self._buffer
    if position >= self._buffer_offset and position < buffer_end then
        local relative = position - self._buffer_offset + 1
        return self._buffer:sub(relative, relative)
    end
    gzip_set_offset(self, position)
    local byte = self._gzip:read(1)
    if byte == "" then
        self._reader_pos = position
        return nil
    end
    self._buffer, self._buffer_offset = byte, position
    self._reader_pos = position + 1
    return byte
end

function methods:byte_at(position)
    return gzip_byte_at(self, position)
end

local function gzip_read_line(self, offset)
    if offset >= self._size then return nil end
    gzip_set_offset(self, offset)
    local parts = {}
    while true do
        local newline = self._buffer:find("\n", 1, true)
        if newline ~= nil then
            local line = table.concat(parts) .. self._buffer:sub(1, newline - 1)
            local next_offset = self._buffer_offset + newline
            self._buffer = self._buffer:sub(newline + 1)
            self._buffer_offset = next_offset
            self._last_next_offset = next_offset
            return line
        end
        parts[#parts + 1] = self._buffer
        self._buffer = ""
        self._buffer_offset = self._reader_pos
        local chunk = self._gzip:read(65536)
        if chunk == "" then
            self._last_next_offset = self._reader_pos
            return table.concat(parts)
        end
        self._buffer = chunk
        self._reader_pos = self._buffer_offset + #chunk
    end
end

function methods:read_gzip_line(offset)
    return gzip_read_line(self, offset)
end

function methods:last_next_offset()
    return self._last_next_offset
end

local function open_gzip(path, identity, skip_blank, strip_cr, comment, max_line_bytes, prefix)
    local file = assert(io.open(path, "rb"))
    local ok, result = pcall(function()
        local compressed_size = assert(file:seek("end"))
        assert(compressed_size >= 0 and compressed_size < 2^53, "gzip line source size exceeds exact integer range")
        assert(file:seek("set", 0))
        local reader = gzip.open(path, gzip_messages)
        local size = 0
        while true do
            local chunk = reader:read(65536)
            if chunk == "" then break end
            size = size + #chunk
            assert(size < 2^53, "gzip line source size exceeds exact integer range")
        end
        reader:close()
        local line_prefix = "lines-gzip-v1:" .. prefix
        local fingerprint
        if identity then
            fingerprint = line_prefix .. ("external:%d:%s"):format(size, identity)
        else
            assert(file:seek("set", 0))
            local digest = identify(function()
                local chunk, message = file:read(65536)
                if message then error(message, 0) end
                return chunk
            end)
            assert(file:seek() == compressed_size, "line source changed during fingerprinting")
            fingerprint = line_prefix .. ("size=%d:polynomial-257-65599:%s"):format(size, digest)
        end
        local source = gzip.open(path, gzip_messages)
        return setmetatable({ _gzip = source, _size = size, _identity = fingerprint,
            _skip_blank = skip_blank, _max_line_bytes = max_line_bytes, _strip_cr = strip_cr,
            _comment = comment, _buffer = "", _buffer_offset = 0, _reader_pos = 0,
            _last_next_offset = 0 }, metatable)
    end)
    assert(file:close())
    if not ok then error(result, 0) end
    return result
end

return function(path, options)
    capture.require_eager("opening a line source")
    replay.reject("opening a line source")
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true), "expected a line source path")
    local identity, skip_blank, strip_cr, comment, max_line_bytes, prefix = validate_options(options)
    local probe = assert(io.open(path, "rb"))
    local magic = probe:read(2)
    probe:close()
    if magic == gzip.magic then
        return open_gzip(path, identity, skip_blank, strip_cr, comment, max_line_bytes, prefix)
    end
    return open_plain(path, identity, skip_blank, strip_cr, comment, max_line_bytes, prefix)
end
