-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local runtime = require("snowmoon.backend.rocm.runtime")

local device = { is_available = runtime.is_available }
local supported = { float32 = true, int32 = true, int64 = true, bool = true }
local active, peak = 0, 0

function device.allocate(bytes, format)
    assert(supported[format.name], "ROCm storage does not support " .. format.name)
    local api = runtime.load()
    if bytes == 0 then return end
    local pointer = ffi.new("void *[1]")
    local status = api.hip.hipMalloc(pointer, bytes)
    if status == 2 then
        memory.collect()
        status = api.hip.hipMalloc(pointer, bytes)
    end
    api.check(status, "hipMalloc")
    active = active + bytes
    peak = math.max(active, peak)
    -- hipFree waits for work on the device before retiring the allocation.
    return ffi.gc(ffi.cast(format.pointer, pointer[0]), function(result)
        if api.hip.hipFree(result) == 0 then active = active - bytes end
    end)
end

function device.copy(destination, source, bytes, destination_device, source_device)
    local api = runtime.load()
    local kind = destination_device == source_device and 3 or (destination_device == "rocm" and 1 or 2)
    api.check(api.hip.hipMemcpyWithStream(destination, source, bytes, kind, nil), "hipMemcpyWithStream")
end

function device.zero(destination, bytes)
    local api = runtime.load()
    api.check(api.hip.hipMemsetAsync(destination, 0, bytes, nil), "hipMemsetAsync")
end

function device.synchronize()
    capture.require_eager("synchronizing ROCm")
    replay.reject("synchronizing ROCm")
    local api = runtime.load()
    api.check(api.hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
end

function device.stats()
    return { allocated_bytes = active, peak_allocated_bytes = peak }
end

function device.info()
    local api = runtime.load()
    return { gpu = api.name, hip_version = api.version }
end

return device
