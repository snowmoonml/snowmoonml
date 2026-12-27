-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Streaming gzip reader backed by system zlib. Used by WebDataset shards; the
-- engine remains Python-free and plain tar shards never load zlib.

local ffi = require("ffi")

ffi.cdef[[
typedef void *snowmoon_gzfile;
snowmoon_gzfile gzopen(const char *path, const char *mode);
int gzread(snowmoon_gzfile file, void *buffer, unsigned int length);
int gzwrite(snowmoon_gzfile file, const void *buffer, unsigned int length);
long gzseek(snowmoon_gzfile file, long offset, int whence);
int gzclose(snowmoon_gzfile file);
const char *gzerror(snowmoon_gzfile file, int *errnum);
typedef struct snowmoon_z_stream_s {
    unsigned char *next_in;
    unsigned int avail_in;
    unsigned long total_in;
    unsigned char *next_out;
    unsigned int avail_out;
    unsigned long total_out;
    char *msg;
    void *state;
    void *zalloc;
    void *zfree;
    void *opaque;
    int data_type;
    unsigned long adler;
    unsigned long reserved;
} snowmoon_z_stream;
const char *zlibVersion(void);
int inflateInit2_(snowmoon_z_stream *strm, int windowBits, const char *version, int stream_size);
int inflate(snowmoon_z_stream *strm, int flush);
int inflateEnd(snowmoon_z_stream *strm);
int deflateInit2_(snowmoon_z_stream *strm, int level, int method, int windowBits,
    int memLevel, int strategy, const char *version, int stream_size);
int deflate(snowmoon_z_stream *strm, int flush);
int deflateEnd(snowmoon_z_stream *strm);
unsigned long deflateBound(snowmoon_z_stream *strm, unsigned long sourceLen);
]]

local library
local methods = {}
local metatable = { __index = methods }
local default_messages = {
    zlib = "WebDataset gzip shards require zlib (libz)",
    open = "cannot open WebDataset gzip shard: ",
    truncated = "truncated WebDataset tar gzip stream",
    read = "cannot read WebDataset gzip shard",
    seek = "cannot seek WebDataset gzip shard",
    closed = "WebDataset gzip reader is closed",
}

local function zlib(messages)
    if library ~= nil then return library end
    for _, name in ipairs({ "z", "libz.so.1", "libz.so", "libz.dylib" }) do
        local ok, loaded = pcall(ffi.load, name)
        if ok then library = loaded return library end
    end
    error((messages or default_messages).zlib, 0)
end

local function open_stream(path, messages)
    messages = messages or default_messages
    local api = zlib(messages)
    local handle = api.gzopen(path, "rb")
    if handle == nil then error(messages.open .. path, 0) end
    return setmetatable({ _file = handle, _closed = false, _offset = 0, _api = api,
        _messages = messages }, metatable)
end

local function read_chunk(self, buffer, count)
    local received = self._api.gzread(self._file, buffer, count)
    if received < count then
        local error_number = ffi.new("int[1]")
        self._api.gzerror(self._file, error_number)
        if error_number[0] == -5 then error(self._messages.truncated, 0) end
        if received < 0 or error_number[0] < 0 then error(self._messages.read, 0) end
    end
    return received
end

function methods:read(count)
    assert(not self._closed, self._messages.closed)
    assert(type(count) == "number" and count >= 0 and count < 2^53 and count % 1 == 0,
        "invalid gzip read length")
    if count == 0 then return "" end
    local parts, remaining = {}, count
    local capacity = math.min(remaining, 65536)
    local buffer = ffi.new("uint8_t[?]", capacity)
    while remaining > 0 do
        local requested = math.min(remaining, capacity)
        local received = read_chunk(self, buffer, requested)
        if received == 0 then break end
        parts[#parts + 1] = ffi.string(buffer, received)
        remaining = remaining - received
    end
    local result = table.concat(parts)
    self._offset = self._offset + #result
    return result
end

function methods:skip(count)
    assert(not self._closed, self._messages.closed)
    assert(type(count) == "number" and count >= 0 and count < 2^53 and count % 1 == 0,
        "invalid gzip skip length")
    local remaining = count
    local buffer = ffi.new("uint8_t[?]", 65536)
    while remaining > 0 do
        local requested = math.min(remaining, 65536)
        local received = read_chunk(self, buffer, requested)
        if received == 0 then return false end
        remaining = remaining - received
        self._offset = self._offset + received
    end
    return true
end

function methods:seek(offset)
    assert(not self._closed, self._messages.closed)
    assert(type(offset) == "number" and offset >= 0 and offset < 2^53 and offset % 1 == 0,
        "invalid gzip seek offset")
    local position = self._api.gzseek(self._file, offset, 0)
    if position < 0 then error(self._messages.seek, 0) end
    self._offset = position
    return position
end

function methods:close()
    if self._closed then return end
    self._closed = true
    self._api.gzclose(self._file)
    self._file = nil
end

local writer_methods = {}
local writer_metatable = { __index = writer_methods }
local default_writer_messages = {
    zlib = "gzip output requires zlib (libz)",
    open = "cannot open gzip output: ",
    write = "cannot write gzip output",
    close = "cannot close gzip output",
}

local function open_writer(path, messages, level)
    messages = messages or default_writer_messages
    if level ~= nil then
        assert(type(level) == "number" and level >= 0 and level <= 9 and level % 1 == 0,
            "gzip writer level must be an exact integer from 0 through 9")
    end
    local api = zlib(messages)
    local handle = api.gzopen(path, level == nil and "wb" or ("wb" .. level))
    if handle == nil then error(messages.open .. path, 0) end
    return setmetatable({ _file = handle, _closed = false, _api = api,
        _messages = messages }, writer_metatable)
end

function writer_methods:write(data)
    assert(not self._closed, self._messages.closed or "gzip writer is closed")
    assert(type(data) == "string", "gzip write expects a string")
    local offset = 1
    while offset <= #data do
        local part = data:sub(offset, offset + 1048575)
        local written = self._api.gzwrite(self._file, part, #part)
        if written ~= #part then error(self._messages.write, 0) end
        offset = offset + #part
    end
    return true
end

function writer_methods:close()
    if self._closed then return end
    self._closed = true
    local status = self._api.gzclose(self._file)
    self._file = nil
    if status ~= 0 then error(self._messages.close, 0) end
end

local function inflate_raw(data, size, messages)
    assert(type(data) == "string", "gzip inflate expects a string")
    assert(type(size) == "number" and size >= 0 and size < 2^31 and size % 1 == 0,
        "invalid gzip inflate output size")
    local api = zlib(messages)
    local capacity = math.min(65536, size + 1)
    local output = ffi.new("uint8_t[?]", capacity)
    local stream = ffi.new("snowmoon_z_stream")
    if #data > 0 then stream.next_in = ffi.cast("unsigned char *", data) end
    stream.avail_in = #data
    local status = api.inflateInit2_(stream, -15, api.zlibVersion(), ffi.sizeof("snowmoon_z_stream"))
    if status ~= 0 then error("zlib inflateInit2 failed: " .. tostring(status), 0) end
    local ok, result = pcall(function()
        local parts = {}
        while true do
            local previous = tonumber(stream.total_out)
            local available = math.min(capacity, size - previous + 1)
            local incoming = stream.avail_in
            stream.next_out, stream.avail_out = output, available
            local result = api.inflate(stream, 0)
            local produced = available - stream.avail_out
            assert(previous + produced <= size, "invalid raw deflate stream: output exceeds declared size")
            if produced > 0 then parts[#parts + 1] = ffi.string(output, produced) end
            if result == 1 then
                assert(previous + produced == size and stream.avail_in == 0, "invalid raw deflate stream")
                return table.concat(parts)
            end
            assert(result == 0 and (produced > 0 or stream.avail_in < incoming), "invalid raw deflate stream")
        end
    end)
    local finished = api.inflateEnd(stream)
    if not ok then error(result, 0) end
    assert(finished == 0, "invalid raw deflate stream")
    return result
end

local function deflate_raw(data, level, messages)
    assert(type(data) == "string", "gzip deflate expects a string")
    level = level or 6
    assert(type(level) == "number" and level >= 0 and level <= 9 and level % 1 == 0,
        "gzip deflate level must be an integer from 0 through 9")
    local api = zlib(messages)
    local stream = ffi.new("snowmoon_z_stream")
    if #data > 0 then stream.next_in = ffi.cast("unsigned char *", data) end
    stream.avail_in = #data
    local status = api.deflateInit2_(stream, level, 8, -15, 8, 0, api.zlibVersion(),
        ffi.sizeof("snowmoon_z_stream"))
    if status ~= 0 then error("zlib deflateInit2 failed: " .. tostring(status), 0) end
    local bound = tonumber(api.deflateBound(stream, #data))
    assert(bound < 2^31, "gzip deflate output exceeds supported size")
    local output = ffi.new("uint8_t[?]", math.max(1, bound))
    stream.next_out = output
    stream.avail_out = bound
    local result = api.deflate(stream, 4)
    local total = tonumber(stream.total_out)
    local finished = api.deflateEnd(stream)
    if result ~= 1 or finished ~= 0 then error("raw deflate compression failed", 0) end
    return ffi.string(output, total)
end

local gzip = {}
gzip.magic = "\31\139"
gzip.open = open_stream
gzip.writer = open_writer
gzip.inflate_raw = inflate_raw
gzip.deflate_raw = deflate_raw

return gzip
