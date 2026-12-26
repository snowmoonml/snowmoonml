-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local dtype = require("snowmoon.core.dtype")
local identify = require("snowmoon.data.fingerprint")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

ffi.cdef[[
void *mmap(void *address, size_t length, int protection, int flags, int fd, long offset);
int munmap(void *address, size_t length);
]]

local methods = {}
local mapping_methods = {}
local source_fields = { record_size = true, offset = true, count = true, drop_last = true, fingerprint = true }
local tensor_fields = { dtype = true, shape = true }
local source_metatable = { __index = methods }
local mapping_metatable = { __index = mapping_methods }

local function close_mapping(mapping)
    if mapping._unmapped then return end
    mapping._unmapped = true
    local pointer = mapping._pointer
    mapping._pointer = nil
    if pointer ~= nil then
        assert(ffi.C.munmap(pointer, mapping._size) == 0, "cannot unmap memmap source")
    end
end

function mapping_methods:release_view()
    self._views = self._views - 1
    if self._source_open == false and self._views == 0 then close_mapping(self) end
end

local function new_mapping(path, size)
    local pointer
    if size > 0 then
        local fd = ffi.C.open(path, 0)
        assert(fd >= 0, "cannot open memmap file: " .. path .. ": " .. ffi.string(ffi.C.strerror(ffi.errno())))
        pointer = ffi.C.mmap(nil, size, 1, 2, fd, 0) -- PROT_READ, MAP_PRIVATE
        local error_number = ffi.errno()
        local closed = ffi.C.close(fd)
        if pointer == nil or ffi.cast("intptr_t", pointer) == -1 then
            error("cannot map memmap file: " .. path .. ": " .. ffi.string(ffi.C.strerror(error_number)), 0)
        end
        assert(closed == 0, "cannot close memmap file: " .. path)
    end
    local mapping = setmetatable({ _pointer = pointer, _size = size, _views = 0,
        _source_open = true, _unmapped = false }, mapping_metatable)
    mapping_metatable.__gc = function(self)
        if not self._unmapped and self._views == 0 then pcall(close_mapping, self) end
    end
    return mapping
end

local function retain_view(mapping)
    mapping._views = mapping._views + 1
    local owner = { _mapping = mapping }
    setmetatable(owner, { __gc = function(self)
        if self._mapping then
            local value = self._mapping
            self._mapping = nil
            value:release_view()
        end
    end })
    return owner
end

local function assert_open(self)
    assert(not self._closed, "memmap source is closed")
end

local function exact(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "memmap source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return 0
end

function methods:validate_cursor(index)
    assert_open(self)
    assert(type(index) == "number" and index >= 0 and index <= self._count and index % 1 == 0,
        "invalid memmap source cursor")
end

function methods:read(index)
    assert_open(self)
    self:validate_cursor(index)
    if index == self._count then return nil end
    local mapping = self._mapping
    local address = ffi.cast("uint8_t *", mapping._pointer) + self._offset + index * self._record_size
    return ffi.string(address, self._record_size), index + 1
end

function methods:tensor(index, options)
    assert_open(self)
    self:validate_cursor(index)
    assert(index < self._count, "memmap tensor index is out of range")
    assert(options == nil or type(options) == "table", "memmap tensor options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(tensor_fields[key], "unknown memmap tensor option: " .. tostring(key))
    end
    assert(ffi.abi("le"), "memmap tensor views require a little-endian host")
    local format = dtype.resolve(options.dtype or "float32")
    local shape = options.shape
    if shape == nil then
        assert(self._record_size % format.bytes == 0,
            "memmap record_size must be a multiple of dtype size")
        shape = { self._record_size / format.bytes }
    else
        layout.dense_length(shape, "memmap tensor shape", function(extent)
            return type(extent) == "number" and extent >= 0 and extent < 2^53 and extent % 1 == 0
        end)
    end
    local strides, count = layout.contiguous(shape)
    assert(count * format.bytes == self._record_size,
        "memmap tensor shape and dtype do not match record_size")
    local mapping = self._mapping
    local address = ffi.cast("uint8_t *", mapping._pointer) + self._offset + index * self._record_size
    local buffer = { data = ffi.cast(format.pointer, address), device = "cpu", dtype = format.name,
        version = 0, readonly = true }
    buffer.owner = retain_view(mapping)
    return tensor.alias({ buffer = buffer }, shape, strides, 0, count)
end

function methods:close()
    if self._closed then return end
    self._closed = true
    local mapping = self._mapping
    self._mapping = nil
    if mapping then
        mapping._source_open = false
        if mapping._views == 0 then close_mapping(mapping) end
    end
end

return function(path, options)
    capture.require_eager("opening a memmap source")
    replay.reject("opening a memmap source")
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "expected a memmap source path")
    assert(options == nil or type(options) == "table", "memmap source options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(source_fields[key], "unknown memmap source option: " .. tostring(key))
    end
    local record_size = exact(options.record_size, "record_size", 1)
    local offset = options.offset == nil and 0 or exact(options.offset, "offset", 0)
    assert(options.drop_last == nil or type(options.drop_last) == "boolean",
        "memmap source drop_last must be a boolean")
    local drop_last = options.drop_last == true
    local identity = options.fingerprint
    assert(identity == nil or (type(identity) == "string" and identity ~= ""),
        "memmap source fingerprint must be nonempty")
    local file = assert(io.open(path, "rb"), "cannot read memmap file: " .. path)
    local size = assert(file:seek("end"))
    file:close()
    assert(size >= 0 and size < 2^53, "memmap source size exceeds exact integer range")
    assert(offset <= size, "memmap source offset exceeds file size")
    local remaining = size - offset
    local count
    if options.count ~= nil then
        count = exact(options.count, "count", 0)
        assert(offset + count * record_size <= size, "memmap source count exceeds file size")
    else
        local partial = remaining % record_size
        if partial ~= 0 and not drop_last then
            error("memmap file length is not aligned to record_size", 0)
        end
        count = math.floor(remaining / record_size)
    end
    local mapping = new_mapping(path, size)
    local length = count * record_size
    local prefix = ("memmap-v1:record_size=%.0f:offset=%.0f:count=%.0f:"):format(record_size, offset, count)
        .. (drop_last and "drop_last=1:" or "")
    local final_identity
    if identity then
        final_identity = prefix .. ("external:%d:%s"):format(length, identity)
    else
        local position = 0
        local digest = identify(function()
            if position >= length then return nil end
            local chunk = math.min(65536, length - position)
            local result = ffi.string(ffi.cast("uint8_t *", mapping._pointer) + offset + position, chunk)
            position = position + chunk
            return result
        end)
        final_identity = prefix .. "polynomial-257-65599:" .. digest
    end
    return setmetatable({ _mapping = mapping, _record_size = record_size, _offset = offset,
        _count = count, _identity = final_identity, _closed = false }, source_metatable)
end
