local create_allocator = require("snowmoon.backend.cuda.allocator")
local runtime = require("snowmoon.backend.cuda.runtime")

local cuda = { is_available = runtime.is_available }
local allocator

local function cache()
    if not allocator then
        allocator = create_allocator(runtime.load())
    end
    return allocator
end

function cuda.allocate(bytes, pointer_type)
    local active = cache()
    if bytes > 0 then
        return active.allocate(bytes, pointer_type)
    end
end

function cuda.copy(destination, destination_device, source, source_device, bytes)
    local api = runtime.load()
    local kind = destination_device == source_device and 3 or (destination_device == "cuda" and 1 or 2)
    if kind == 3 then
        api.check(api.cudart.cudaMemcpyAsync(destination, source, bytes, kind, nil), "cudaMemcpyAsync device-to-device")
    else
        api.check(api.cudart.cudaMemcpy(destination, source, bytes, kind), "cudaMemcpy")
    end
end

function cuda.zero(destination, bytes)
    local api = runtime.load()
    api.check(api.cudart.cudaMemsetAsync(destination, 0, bytes, nil), "cudaMemsetAsync")
end

function cuda.stats()
    return cache().stats()
end

function cuda.block_stats()
    return cache().block_stats()
end

function cuda.snapshot()
    local active = cache()
    local free, total = runtime.load().memory_info()
    return { pool = active.stats(), bins = active.block_stats(), device = { free_bytes = free, total_bytes = total } }
end

function cuda.set_limit(bytes)
    return cache().set_limit(bytes)
end

function cuda.empty_cache()
    if allocator then allocator.empty_cache() end
end

return cuda
