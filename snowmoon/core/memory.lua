local ffi = require("ffi")

ffi.cdef[[
void *malloc(size_t size);
void free(void *ptr);
]]

local memory = {}
local cuda

function memory.register_cuda(backend)
    cuda = backend
end

function memory.allocate(count, dtype, device)
    local bytes = count * dtype.bytes
    assert(bytes < 2^53, "allocation size exceeds exact integer range")
    if device == "cuda" then
        assert(cuda, "CUDA backend is unavailable")
        return cuda.allocate(bytes, dtype.pointer)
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
        cuda.copy(destination, destination_device, source, source_device, bytes)
    end
    -- A pointer with an offset does not keep its allocation alive.
    return source_owner
end

function memory.zero(destination, device, bytes)
    if device == "cpu" then
        ffi.fill(destination, bytes)
    else
        cuda.zero(destination, bytes)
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
