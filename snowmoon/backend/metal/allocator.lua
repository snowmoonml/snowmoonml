-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local allocator = {}

function allocator.new(device, recommendation)
    local limit = recommendation > 0 and recommendation or math.huge
    local peak, collections, rejections = 0, 0, 0
    local pool = {}

    local function footprint()
        local bytes = device.allocated()
        peak = math.max(peak, bytes)
        return bytes
    end

    local function reclaim()
        collections = collections + 1
        device.collect()
        -- The pending batch can retain buffers whose tensors have been collected.
        device.synchronize()
        return footprint()
    end

    local function try_allocate(bytes, allocated)
        if bytes > limit - allocated then return nil end
        local buffer, result = device.allocate(bytes)
        if not buffer then return nil, result end
        -- The driver can charge more than the requested buffer length.
        local observed = footprint()
        if observed <= limit then return buffer, result end
        device.release(buffer)
        return nil, nil, observed
    end

    local function reject(bytes, allocated)
        rejections = rejections + 1
        error(("Metal memory limit exceeded (%d bytes allocated, %d requested, %d-byte limit)")
            :format(allocated, bytes, limit), 2)
    end

    function pool.allocate(bytes)
        local allocated = footprint()
        if bytes > limit then reject(bytes, allocated) end
        local buffer, result = try_allocate(bytes, allocated)
        if buffer then return buffer, result end
        allocated = reclaim()
        if bytes > limit - allocated then reject(bytes, allocated) end
        local observed
        buffer, result, observed = try_allocate(bytes, allocated)
        if buffer then return buffer, result end
        if result then error(result, 2) end
        if observed then
            rejections = rejections + 1
            error(("Metal memory limit exceeded (%d bytes after allocating %d bytes, %d-byte limit)")
                :format(observed, bytes, limit), 2)
        end
        reject(bytes, footprint())
    end

    function pool.set_limit(bytes)
        assert(bytes == nil or (type(bytes) == "number" and bytes >= 0 and bytes < 2^53 and bytes % 1 == 0),
            "Metal memory limit must be a nonnegative integer byte count or nil")
        local next_limit = bytes or (recommendation > 0 and recommendation or math.huge)
        local used = footprint()
        if used > next_limit then used = reclaim() end
        assert(used <= next_limit, ("Metal memory limit is below the current footprint (%d bytes)"):format(used))
        limit = next_limit
    end

    function pool.stats()
        return { driver_allocated_bytes = footprint(), peak_driver_allocated_bytes = peak,
            memory_limit_bytes = limit < math.huge and limit or nil, pressure_collections = collections,
            limit_rejections = rejections }
    end

    return pool
end

return allocator
