-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local create_allocator = require("snowmoon.backend.cuda.allocator")
local runtime = require("snowmoon.backend.cuda.runtime")
local stream = require("snowmoon.backend.cuda.stream")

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

-- Only for private temporaries after their final use has been submitted to CUDA.
function cuda.allocate_scratch(count, dtype)
    local bytes = count * dtype.bytes
    assert(bytes > 0 and bytes < 2^53, "invalid CUDA scratch size")
    return cache().allocate(bytes, dtype.pointer, true)
end

function cuda.copy(destination, destination_device, source, source_device, bytes)
    local api = runtime.load()
    local kind = destination_device == source_device and 3 or (destination_device == "cuda" and 1 or 2)
    local handle = stream.handle()
    if kind == 3 or handle ~= nil then
        api.check(api.cudart.cudaMemcpyAsync(destination, source, bytes, kind, handle), "cudaMemcpyAsync")
        if kind ~= 3 then stream.synchronize() end
    else
        api.check(api.cudart.cudaMemcpy(destination, source, bytes, kind), "cudaMemcpy")
    end
end

function cuda.zero(destination, bytes)
    local api = runtime.load()
    api.check(api.cudart.cudaMemsetAsync(destination, 0, bytes, stream.handle()), "cudaMemsetAsync")
end

function cuda.stats()
    return cache().stats()
end

function cuda.block_stats()
    return cache().block_stats()
end

function cuda.reset_peak()
    return cache().reset_peak()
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
