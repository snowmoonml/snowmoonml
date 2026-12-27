-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local gzip = require("snowmoon.data.gzip")
local identify = require("snowmoon.data.fingerprint")
local replay = require("snowmoon.core.replay")

local methods = {}
local metatable = { __index = methods }
local gzip_messages = {
    zlib = "gzip byte source requires zlib (libz)",
    open = "cannot open gzip byte source: ",
    truncated = "truncated gzip byte source stream",
    read = "cannot read gzip byte source",
    seek = "cannot seek gzip byte source",
    closed = "gzip byte source reader is closed",
}

local function seek(source, offset)
    if source._offset ~= offset then
        assert(source._file:seek("set", offset))
        source._offset = offset
    end
end

function methods:fingerprint()
    assert(self._file or self._gzip, "byte source is closed")
    return self._identity
end

function methods:initial_cursor()
    assert(self._file or self._gzip, "byte source is closed")
    return 0
end

function methods:validate_cursor(offset)
    assert(self._file or self._gzip, "byte source is closed")
    assert(type(offset) == "number" and offset >= 0 and offset <= self._size and offset % 1 == 0,
        "invalid byte source offset")
    assert(offset == self._size or offset % self._chunk_size == 0,
        "byte source offset is not a chunk boundary")
end

function methods:read(offset)
    assert(self._file or self._gzip, "byte source is closed")
    self:validate_cursor(offset)
    if offset == self._size then return nil end
    local count = math.min(self._chunk_size, self._size - offset)
    if self._drop_last and count < self._chunk_size then return nil end
    if self._file then
        seek(self, offset)
        local data, message = self._file:read(count)
        self._offset = nil
        assert(data ~= nil and #data == count, message or "byte source changed while reading")
        local next_offset = offset + #data
        self._offset = next_offset
        return data, next_offset
    end
    if self._gzip_pos ~= offset then
        local position = self._gzip:seek(offset)
        if position ~= offset then error(gzip_messages.seek, 0) end
        self._gzip_pos = offset
    end
    local data = self._gzip:read(count)
    assert(#data == count, "byte source changed while reading")
    local next_offset = offset + #data
    self._gzip_pos = next_offset
    return data, next_offset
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
    assert(type(options) == "table", "byte source options must be a table")
    for key in next, options do
        assert(key == "chunk_size" or key == "fingerprint" or key == "drop_last",
            "unknown byte source option: " .. tostring(key))
    end
    local chunk_size = options.chunk_size == nil and 4096 or options.chunk_size
    assert(type(chunk_size) == "number" and chunk_size >= 1 and chunk_size < 2^53
        and chunk_size % 1 == 0, "byte source chunk_size must be a positive exact integer")
    assert(options.drop_last == nil or type(options.drop_last) == "boolean",
        "byte source drop_last must be a boolean")
    local drop_last = options.drop_last == true
    local identity = options.fingerprint
    assert(identity == nil or (type(identity) == "string" and identity ~= ""),
        "byte source fingerprint must be nonempty")
    return chunk_size, drop_last, identity
end

local function open_gzip(path, chunk_size, drop_last, identity)
    local file = assert(io.open(path, "rb"))
    local ok, result = pcall(function()
        local compressed_size = assert(file:seek("end"))
        assert(compressed_size >= 0 and compressed_size < 2^53, "byte source size exceeds exact integer range")
        assert(file:seek("set", 0))
        local reader = gzip.open(path, gzip_messages)
        local size = 0
        while true do
            local chunk = reader:read(65536)
            if chunk == "" then break end
            size = size + #chunk
            assert(size < 2^53, "byte source size exceeds exact integer range")
        end
        reader:close()
        local prefix = "bytes-gzip-v1:chunk_size=" .. string.format("%.0f", chunk_size)
            .. (drop_last and ":drop_last=1" or "") .. ":"
        local fingerprint
        if identity then
            fingerprint = prefix .. ("external:%d:%s"):format(size, identity)
        else
            assert(file:seek("set", 0))
            local digest = identify(function()
                local chunk, message = file:read(65536)
                if message then error(message, 0) end
                return chunk
            end)
            assert(file:seek() == compressed_size, "byte source changed during fingerprinting")
            fingerprint = prefix .. ("size=%d:polynomial-257-65599:%s"):format(size, digest)
        end
        return setmetatable({ _gzip = gzip.open(path, gzip_messages), _gzip_pos = 0,
            _size = size, _chunk_size = chunk_size, _drop_last = drop_last,
            _identity = fingerprint, _closed = false }, metatable)
    end)
    assert(file:close())
    if not ok then error(result, 0) end
    return result
end

return function(path, options)
    capture.require_eager("opening a byte source")
    replay.reject("opening a byte source")
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "expected a byte source path")
    local chunk_size, drop_last, identity = validate_options(options)
    local probe = assert(io.open(path, "rb"))
    local magic = probe:read(2)
    probe:close()
    if magic == gzip.magic then return open_gzip(path, chunk_size, drop_last, identity) end
    local file = assert(io.open(path, "rb"))
    local ok, size, fingerprint = pcall(function()
        local size = assert(file:seek("end"))
        assert(size >= 0 and size < 2^53, "byte source size exceeds exact integer range")
        assert(file:seek("set", 0))
        local prefix = "bytes-v1:chunk_size=" .. string.format("%.0f", chunk_size)
            .. (drop_last and ":drop_last=1" or "") .. ":"
        if identity then return size, prefix .. ("external:%d:%s"):format(size, identity) end
        local digest = identify(function()
            local chunk, message = file:read(65536)
            if message then error(message, 0) end
            return chunk
        end)
        assert(file:seek() == size, "byte source changed during fingerprinting")
        assert(file:seek("set", 0))
        return size, prefix .. "polynomial-257-65599:" .. digest
    end)
    if not ok then
        file:close()
        error(size, 0)
    end
    return setmetatable({
        _file = file, _offset = 0, _size = size, _chunk_size = chunk_size,
        _drop_last = drop_last, _identity = fingerprint, _closed = false,
    }, metatable)
end
