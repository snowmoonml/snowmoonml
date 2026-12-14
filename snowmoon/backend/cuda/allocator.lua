local ffi = require("ffi")
local memory = require("snowmoon.core.memory")

return function(api, observer)
    local bins = {}
    local malloc = api.cudart.cudaMalloc
    local allocated, reserved, peak, peak_reserved, retries = 0, 0, 0, 0, 0
    local requested, peak_requested = 0, 0
    local allocator = {}

    function allocator.empty_cache()
        if reserved == allocated then return end
        api.check(api.cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize before empty_cache")
        for bytes, bin in pairs(bins) do
            while #bin > 0 do
                api.check(api.cudart.cudaFree(bin[#bin]), "cudaFree")
                bin[#bin] = nil
                reserved = reserved - bytes
            end
        end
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
        local raw = bin[#bin]
        if raw ~= nil then
            bin[#bin] = nil
        else
            local status = malloc(result, capacity)
            if status == 2 then -- cudaErrorMemoryAllocation
                retries = retries + 1
                api.cudart.cudaGetLastError()
                memory.collect()
                allocator.empty_cache()
                status = malloc(result, capacity)
            end
            if status ~= 0 then api.check(status, "cudaMalloc") end
            reserved = reserved + capacity
            peak_reserved = math.max(peak_reserved, reserved)
            bin.fresh_allocations = bin.fresh_allocations + 1
        end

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
            peak_allocated_bytes = peak, peak_reserved_bytes = peak_reserved, pressure_retries = retries }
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
