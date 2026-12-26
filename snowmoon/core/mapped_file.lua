-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
int open(const char *pathname, int flags, ...);
int close(int fd);
long lseek(int fd, long offset, int whence);
void *mmap(void *address, size_t length, int protection, int flags, int fd, long offset);
int munmap(void *address, size_t length);
char *strerror(int error);
]]

local mapped_file = {}
local mapping_methods = {}
local mapping_metatable = { __index = mapping_methods }

function mapping_methods:retain()
    local pointer = assert(self._pointer, "mapped file is closed")
    self._retained = true
    return pointer
end

function mapping_methods:size() return self._size end

function mapping_methods:read_string(offset, length)
    assert(self._pointer ~= nil, "mapped file is closed")
    assert(type(offset) == "number" and type(length) == "number" and offset >= 0 and length >= 0
        and offset + length <= self._size, "mapped file read is out of bounds")
    if length == 0 then return "" end
    return ffi.string(ffi.cast("const char *", self._pointer) + offset, length)
end

function mapping_methods:address(offset, length)
    assert(self._pointer ~= nil, "mapped file is closed")
    assert(type(offset) == "number" and type(length) == "number" and offset >= 0 and length >= 0
        and offset + length <= self._size, "mapped file range is out of bounds")
    return ffi.cast("uint8_t *", self._pointer) + offset
end

function mapping_methods:close()
    local pointer = self._pointer
    self._pointer = nil
    if pointer ~= nil and not self._retained then
        assert(ffi.C.munmap(pointer, self._size) == 0, "munmap failed")
        ffi.gc(pointer, nil)
    end
end

function mapped_file.open(path)
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "expected a mapped file path")
    local fd = ffi.C.open(path, 0)
    assert(fd >= 0, "unable to open mapped file: " .. path)
    local ok, pointer, length = pcall(function()
        -- Measure and map the same opened file even if the path is replaced.
        local size = tonumber(ffi.C.lseek(fd, 0, 2)) -- SEEK_END
        assert(size >= 0, "unable to measure mapped file: " .. path)
        assert(size < 2^53, "mapped file exceeds exact integer range")
        if size == 0 then return nil, size end
        local address = ffi.C.mmap(nil, size, 1, 2, fd, 0) -- PROT_READ, MAP_PRIVATE
        local error_number = ffi.errno()
        if address == nil or ffi.cast("intptr_t", address) == -1 then
            error("unable to map file: " .. path .. ": " .. ffi.string(ffi.C.strerror(error_number)), 0)
        end
        local owner = ffi.gc(ffi.cast("uint8_t *", address), function(value) ffi.C.munmap(value, size) end)
        return owner, size
    end)
    local closed = ffi.C.close(fd)
    if not ok then error(pointer, 0) end
    assert(closed == 0, "unable to close mapped file: " .. path)
    return setmetatable({ _pointer = pointer, _size = length }, mapping_metatable)
end

return mapped_file
