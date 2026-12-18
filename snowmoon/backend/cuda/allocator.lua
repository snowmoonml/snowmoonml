local ffi = require("ffi")
local memory = require("snowmoon.core.memory")

local sample_interval = 256 * 1024 * 1024

return function(api, observer)
    local bins = {}
    local malloc = api.cudart.cudaMalloc
    local allocated, reserved, peak, peak_reserved, retries = 0, 0, 0, 0, 0
    local requested, peak_requested = 0, 0
    local limit = math.huge
    local sampled_free, sampled_reserved
    local cache_hits, allocations, releases, released_bytes = 0, 0, 0, 0
    local proactive_collections, pressure_collections, limit_rejections = 0, 0, 0
    local allocator = {}

    local function release_block(bin, bytes)
        api.check(api.cudart.cudaFree(bin[#bin]), "cudaFree")
        bin[#bin] = nil
        reserved = reserved - bytes
        releases = releases + 1
        released_bytes = released_bytes + bytes
    end

    local function trim_cache(bytes_to_release)
        if bytes_to_release <= 0 or reserved == allocated then return end
        local capacities = {}
        for bytes, bin in pairs(bins) do
            if #bin > 0 then capacities[#capacities + 1] = bytes end
        end
        table.sort(capacities)
        api.check(api.cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize before trimming CUDA memory")
        for _, bytes in ipairs(capacities) do
            if bytes >= bytes_to_release then
                release_block(bins[bytes], bytes)
                return
            end
        end
        for i = #capacities, 1, -1 do
            local bytes = capacities[i]
            local bin = bins[bytes]
            while #bin > 0 and bytes_to_release > 0 do
                release_block(bin, bytes)
                bytes_to_release = bytes_to_release - bytes
            end
            if bytes_to_release <= 0 then return end
        end
    end

    function allocator.empty_cache()
        trim_cache(math.huge)
    end

    function allocator.set_limit(bytes)
        assert(bytes == nil or (type(bytes) == "number" and bytes >= 0 and bytes < 2^53 and bytes % 1 == 0),
            "CUDA pool limit must be a nonnegative integer byte count or nil")
        local next_limit = bytes or math.huge
        if next_limit < allocated then memory.collect() end
        assert(next_limit >= allocated,
            ("CUDA pool limit is below live allocations (%d bytes)"):format(allocated))
        trim_cache(reserved - next_limit)
        assert(reserved <= next_limit, "CUDA pool grew while setting its limit")
        limit = next_limit
    end

    local function estimated_free()
        if not api.memory_info then return math.huge end
        if not sampled_free or math.abs(reserved - sampled_reserved) >= sample_interval then
            sampled_free = api.memory_info()
            sampled_reserved = reserved
        end
        return math.max(0, sampled_free - (reserved - sampled_reserved))
    end

    local function take_cached(bin)
        local raw = bin[#bin]
        if raw ~= nil then
            bin[#bin] = nil
            cache_hits = cache_hits + 1
        end
        return raw
    end

    local function reject_limit(capacity)
        limit_rejections = limit_rejections + 1
        error(("CUDA pool limit exceeded: %d bytes live, %d requested after rounding, %d-byte limit")
            :format(allocated, capacity, limit), 0)
    end

    local function malloc_with_limit(result, capacity)
        if reserved + capacity > limit then reject_limit(capacity) end
        return malloc(result, capacity)
    end

    local function allocate_fresh(result, bin, capacity)
        if capacity > limit then reject_limit(capacity) end
        local shortage = math.max(reserved + capacity - limit, capacity - estimated_free())
        local collected = shortage > 0
        if collected then
            proactive_collections = proactive_collections + 1
            memory.collect()
            local raw = take_cached(bin)
            if raw ~= nil then return raw end
            if allocated + capacity > limit then reject_limit(capacity) end
            trim_cache(shortage)
        end

        local status = malloc_with_limit(result, capacity)
        if status == 2 then -- cudaErrorMemoryAllocation
            retries = retries + 1
            api.cudart.cudaGetLastError()
            sampled_free = nil
            if not collected then
                pressure_collections = pressure_collections + 1
                memory.collect()
            end
            local raw = take_cached(bin)
            if raw ~= nil then return raw end
            trim_cache(math.huge)
            status = malloc_with_limit(result, capacity)
        end
        if status ~= 0 then api.check(status, "cudaMalloc") end
        reserved = reserved + capacity
        peak_reserved = math.max(peak_reserved, reserved)
        bin.fresh_allocations = bin.fresh_allocations + 1
        allocations = allocations + 1
    end

    function allocator.allocate(bytes, pointer_type)
        local capacity = 256
        while capacity < bytes do
            capacity = capacity * 2
        end
        if capacity > 1048576 then
            -- Keep four size classes per doubling for large buffers.
            local quantum = capacity / 8
            capacity = math.ceil(bytes / quantum) * quantum
        end
        local bin = bins[capacity]
        if not bin then
            bin = { live_blocks = 0, peak_live_blocks = 0, fresh_allocations = 0 }
            bins[capacity] = bin
        end
        local result
        -- Creating the result slot can collect garbage and put a block back in the bin.
        if #bin == 0 then result = ffi.new("void *[1]") end
        local raw = take_cached(bin)
        if raw == nil then raw = allocate_fresh(result, bin, capacity) end

        bin.live_blocks = bin.live_blocks + 1
        bin.peak_live_blocks = math.max(bin.peak_live_blocks, bin.live_blocks)
        allocated = allocated + capacity
        peak = math.max(peak, allocated)
        requested = requested + bytes
        peak_requested = math.max(peak_requested, requested)
        local origin
        if observer then origin = observer.allocate(bytes, capacity, requested, allocated, reserved) end
        -- Account for the block before boxing the result pointer can run LuaJIT's collector.
        if raw == nil then raw = result[0] end
        -- All GPU users of a recycled block are ordered on the default stream.
        -- Returning a block to the driver goes through empty_cache's fence.
        return ffi.gc(ffi.cast(pointer_type, raw), function()
            bin[#bin + 1] = raw
            bin.live_blocks = bin.live_blocks - 1
            allocated = allocated - capacity
            requested = requested - bytes
            if observer then observer.release(origin, bytes, capacity) end
        end)
    end

    function allocator.stats()
        return { allocated_bytes = allocated, reserved_bytes = reserved, cached_bytes = reserved - allocated,
            requested_bytes = requested, peak_requested_bytes = peak_requested,
            peak_allocated_bytes = peak, peak_reserved_bytes = peak_reserved, pressure_retries = retries,
            limit_bytes = limit < math.huge and limit or nil,
            cache_hits = cache_hits, device_allocations = allocations, device_frees = releases,
            released_bytes = released_bytes, proactive_collections = proactive_collections,
            pressure_collections = pressure_collections, limit_rejections = limit_rejections }
    end

    function allocator.block_stats()
        local snapshot = {}
        for capacity, bin in pairs(bins) do
            snapshot[capacity] = { live_blocks = bin.live_blocks, cached_blocks = #bin,
                peak_live_blocks = bin.peak_live_blocks, fresh_allocations = bin.fresh_allocations }
        end
        return snapshot
    end

    return allocator
end
