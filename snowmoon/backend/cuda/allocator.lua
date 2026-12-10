local ffi = require("ffi")
local memory = require("snowmoon.core.memory")

return function(api)
    local bins = {}
    local allocated, reserved, peak, retries = 0, 0, 0, 0
    local allocator = {}

    local function purge()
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
        local bin = bins[capacity]
        if not bin then
            bin = {}
            bins[capacity] = bin
        end
        local raw = bin[#bin]
        if raw ~= nil then
            bin[#bin] = nil
        else
            local result = ffi.new("void *[1]")
            local status = api.cudart.cudaMalloc(result, capacity)
            if status == 2 then -- cudaErrorMemoryAllocation
                retries = retries + 1
                api.cudart.cudaGetLastError()
                memory.collect()
                purge()
                status = api.cudart.cudaMalloc(result, capacity)
            end
            api.check(status, "cudaMalloc")
            raw = result[0]
            reserved = reserved + capacity
        end

        allocated = allocated + capacity
        peak = math.max(peak, allocated)
        return ffi.gc(ffi.cast(pointer_type, raw), function()
            bin[#bin + 1] = raw
            allocated = allocated - capacity
        end)
    end

    function allocator.stats()
        return { allocated_bytes = allocated, reserved_bytes = reserved, cached_bytes = reserved - allocated,
            peak_allocated_bytes = peak, pressure_retries = retries }
    end

    return allocator
end
