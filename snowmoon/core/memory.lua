-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
void *malloc(size_t size);
void free(void *ptr);
]]

local memory = {}
local backends = {}

function memory.register(name, backend)
    backends[name] = backend
end

function memory.allocate(count, dtype, device)
    local bytes = count * dtype.bytes
    assert(bytes < 2^53, "allocation size exceeds exact integer range")
    if device ~= "cpu" then
        local backend = assert(backends[device], "allocation backend is unavailable for " .. device)
        return backend.allocate(bytes, dtype)
    end
    if count == 0 then
        return nil
    end
    local pointer = ffi.C.malloc(bytes)
    assert(pointer ~= nil, "could not allocate tensor storage")
    return ffi.gc(ffi.cast(dtype.pointer, pointer), ffi.C.free)
end

function memory.copy(destination, destination_device, source, source_device, bytes, source_owner)
    if bytes == 0 then
        return
    end
    if destination_device == "cpu" and source_device == "cpu" then
        ffi.copy(destination, source, bytes)
    else
        assert(destination_device == source_device or destination_device == "cpu" or source_device == "cpu",
            "transfer between accelerator devices through CPU")
        local device = source_device == "cpu" and destination_device or source_device
        local backend = assert(backends[device], "copy backend is unavailable for " .. device)
        backend.copy(destination, source, bytes, destination_device, source_device)
    end
    -- A pointer with an offset does not keep its allocation alive.
    return source_owner
end

function memory.zero(destination, device, bytes, storage)
    if device == "cpu" then
        ffi.fill(destination, bytes)
    else
        assert(backends[device], "fill backend is unavailable for " .. device).zero(destination, bytes, storage)
    end
end

function memory.collect()
    -- Tensor layout state is held by weak keys. Its storage can become unreachable on the second pass.
    collectgarbage("collect")
    collectgarbage("collect")
end

local function finish_scope(ok, ...)
    memory.collect()
    if not ok then error((...), 0) end
    return ...
end

function memory.scope(fn, ...)
    assert(type(fn) == "function", "memory.scope expects a function")
    return finish_scope(pcall(fn, ...))
end

return memory
