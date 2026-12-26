-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

sm.memory.scope(function() end)
sm.memory.empty_cache()
local baseline = sm.memory.stats()

local values = {}
for i = 1, 800 do values[i] = i end
local view = sm.memory.scope(function()
    local base = sm.tensor(values, { 20, 40 }, { device = "cuda" })
    local scratch = sm.tensor(values, { 20, 40 }, { device = "cuda" })
    assert(scratch:get(20, 40) == 800)
    return base:slice(1, 3, 3):slice(2, 4, 6)
end)
local before = sm.memory.stats()
assert(before.allocated_bytes == baseline.allocated_bytes + 4096)
assert(before.requested_bytes == baseline.requested_bytes + 800 * 4)
assert(before.cached_bytes == 4096 and before.reserved_bytes == before.allocated_bytes + before.cached_bytes)

sm.memory.empty_cache()
sm.memory.empty_cache()
local after = sm.memory.stats()
assert(after.allocated_bytes == before.allocated_bytes and after.reserved_bytes == after.allocated_bytes)
assert(after.cached_bytes == 0 and after.pressure_retries == before.pressure_retries)
assert(after.peak_allocated_bytes == before.peak_allocated_bytes)
assert(after.requested_bytes == before.requested_bytes and after.peak_requested_bytes == before.peak_requested_bytes)
check.tensor(view, { 1, 3 }, { 84, 85, 86 })
view:set_(42, 1, 1)
check.tensor(view, { 1, 3 }, { 42, 85, 86 })

view = nil
sm.memory.scope(function() end)
sm.memory.empty_cache()
local released = sm.memory.stats()
assert(released.reserved_bytes == baseline.reserved_bytes and released.allocated_bytes == baseline.allocated_bytes)
assert(released.requested_bytes == baseline.requested_bytes)
assert(released.cached_bytes == 0 and released.peak_allocated_bytes == before.peak_allocated_bytes)
print("PASS CUDA empty_cache preserves a live subview, releases cached blocks, and is idempotent")

local function tensor(size)
    local data = {}
    for i = 1, size do data[i] = i end
    return sm.tensor(data, { size }, { device = "cuda" })
end

local limited_bytes = released.reserved_bytes + 1536
sm.memory.set_limit(limited_bytes)
local live = sm.memory.scope(function() return tensor(200):slice(1, 2, 3) end)
sm.memory.scope(function()
    assert(tensor(100):get(1) == 1)
end)
local limited = sm.memory.snapshot()
assert(limited.pool.limit_bytes == limited_bytes and limited.pool.reserved_bytes == limited_bytes)
assert(limited.bins[1024].live_blocks == 1 and limited.bins[512].cached_blocks == 1)
assert(limited.device.total_bytes > limited_bytes and limited.device.free_bytes <= limited.device.total_bytes)
local compact = tensor(1) -- Reclaim the unused 512-byte block before allocating a different size.
local after_trim = sm.memory.stats()
assert(after_trim.proactive_collections == limited.pool.proactive_collections + 1)
assert(after_trim.device_frees == limited.pool.device_frees + 1 and after_trim.reserved_bytes < limited_bytes)
check.fails("pool limit exceeded", function() tensor(100) end)
check.fails("below live allocations", function() sm.memory.set_limit(0) end)
assert(sm.memory.stats().limit_bytes == limited_bytes and compact:get(1) == 1)
check.tensor(live, { 2 }, { 2, 3 })
assert(limited.bins[512].cached_blocks == 1, "a prior memory snapshot changed")
sm.memory.set_limit(nil)
assert(sm.memory.stats().limit_bytes == nil and tensor(100):get(100) == 100)
live, compact = nil, nil
sm.memory.scope(function() end)
sm.memory.empty_cache()
assert(sm.memory.stats().reserved_bytes == baseline.reserved_bytes)
print("PASS CUDA pool cap, device and pool snapshots, pressure trimming, and cap removal")

do
    local data = {}
    for index = 1, 200 do data[index] = index end
    local held = sm.tensor(data, { 200 }, { device = "cuda" })
    sm.memory.reset_peak()
    local reset = sm.memory.stats()
    assert(reset.peak_allocated_bytes == reset.allocated_bytes
        and reset.peak_requested_bytes == reset.requested_bytes
        and reset.peak_reserved_bytes == reset.reserved_bytes)
    local snapshot = sm.memory.snapshot()
    for _, bin in pairs(snapshot.bins) do
        assert(bin.peak_live_blocks == bin.live_blocks, "reset_peak did not lower bin high-water marks")
    end
    held = nil
    sm.memory.scope(function() end)
    sm.memory.empty_cache()
    sm.memory.reset_peak()
    local cleared = sm.memory.stats()
    assert(cleared.peak_allocated_bytes == cleared.allocated_bytes
        and cleared.peak_requested_bytes == cleared.requested_bytes
        and cleared.peak_reserved_bytes == cleared.reserved_bytes)
end
print("PASS CUDA memory.reset_peak lowers pool and per-bin high-water marks")
