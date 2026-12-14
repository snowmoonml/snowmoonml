local ffi = require("ffi")
local make_allocator = require("snowmoon.backend.cuda.allocator")
local memory = require("snowmoon.core.memory")

local pending, freed, fail_once = {}, 0, false
local synchronizations, synchronized_at_free = 0, 0
local fail_synchronization = false
local api = { cudart = {}, check = function(status) assert(status == 0) end }
function api.cudart.cudaMalloc(result, bytes)
    if fail_once then
        fail_once = false
        return 2
    end
    local owner = ffi.new("uint8_t[?]", bytes)
    local pointer = ffi.cast("void *", owner)
    pending[tostring(pointer)] = owner
    result[0] = pointer
    return 0
end
function api.cudart.cudaFree(pointer)
    local address = tostring(pointer)
    assert(pending[address])
    pending[address], freed = nil, freed + 1
    synchronized_at_free = synchronizations
    return 0
end
function api.cudart.cudaGetLastError() return 2 end
function api.cudart.cudaDeviceSynchronize()
    synchronizations = synchronizations + 1
    return fail_synchronization and 1 or 0
end

local cache = make_allocator(api)
local format = ffi.typeof("float *")
local first = cache.allocate(64, format)
local address = tostring(first)
assert(cache.stats().allocated_bytes == 256 and cache.stats().requested_bytes == 64)
first = nil
collectgarbage("collect")
assert(cache.stats().allocated_bytes == 0 and cache.stats().requested_bytes == 0 and cache.stats().cached_bytes == 256)
local reused = cache.allocate(100, format)
assert(tostring(reused) == address and cache.stats().reserved_bytes == 256)
assert(cache.stats().requested_bytes == 100 and cache.stats().peak_requested_bytes == 100)
reused = nil

fail_once = true
local large = cache.allocate(2000, format)
local stats = cache.stats()
assert(large ~= nil and freed == 1 and stats.pressure_retries == 1)
assert(stats.allocated_bytes == 2048 and stats.reserved_bytes == 2048 and stats.cached_bytes == 0)
assert(stats.requested_bytes == 2000 and stats.peak_requested_bytes == 2000)

-- Moving a collection changes how many blocks overlap even when both
-- iterations request the same sizes and finish with zero live bytes.
local two_bins = make_allocator(api)
local function phase()
    local small = two_bins.allocate(400, format)
    local big = two_bins.allocate(700, format)
    assert(small ~= nil and big ~= nil)
end

local function iteration(collect_between_phases)
    collectgarbage("stop")
    phase()
    if collect_between_phases then
        memory.collect()
        collectgarbage("stop")
    end
    phase()
    memory.collect()
    return two_bins.stats()
end

local early_gc = iteration(true)
assert(early_gc.allocated_bytes == 0 and early_gc.cached_bytes == 1536)
local early_blocks = two_bins.block_stats()
assert(early_blocks[512].fresh_allocations == 1 and early_blocks[1024].fresh_allocations == 1)
assert(early_blocks[512].live_blocks == 0 and early_blocks[512].cached_blocks == 1
    and early_blocks[512].peak_live_blocks == 1)
local late_gc = iteration(false)
assert(late_gc.allocated_bytes == 0 and late_gc.cached_bytes == 3072)
for _ = 1, 4 do
    local repeated = iteration(false)
    assert(repeated.allocated_bytes == 0 and repeated.reserved_bytes == late_gc.reserved_bytes,
        "repeating the same allocation lifetimes grew the cache")
end
local late_blocks = two_bins.block_stats()
for _, bytes in ipairs({ 512, 1024 }) do
    local bin = late_blocks[bytes]
    assert(bin.fresh_allocations == 2 and bin.live_blocks == 0 and bin.cached_blocks == 2
        and bin.peak_live_blocks == 2)
    assert(early_blocks[bytes].fresh_allocations == 1, "old allocation snapshots must stay fixed")
end
collectgarbage("restart")

local gc_during_miss = make_allocator(api)
local function allocate_then_drop()
    assert(gc_during_miss.allocate(64, format) ~= nil)
end
collectgarbage("stop")
allocate_then_drop()
local ffi_new = ffi.new
ffi.new = function(ctype, ...)
    if ctype == "void *[1]" then memory.collect() end
    return ffi_new(ctype, ...)
end
local ok, pointer = pcall(gc_during_miss.allocate, 64, format)
ffi.new = ffi_new
collectgarbage("restart")
assert(ok and pointer ~= nil, tostring(pointer))
local missed = gc_during_miss.block_stats()[256]
assert(missed.fresh_allocations == missed.peak_live_blocks,
    "cache miss reserved a new block despite collection returning reusable storage")

local function read_result_during_gc(ctype, ...)
    if ctype == "void *[1]" then
        return setmetatable({}, { __index = function(slot)
            memory.collect()
            return rawget(slot, "result")
        end, __newindex = function(slot, _, value)
            rawset(slot, "result", value)
        end })
    end
    return ffi_new(ctype, ...)
end
ffi.new = read_result_during_gc
local read_ok, next_result, gc_during_result = pcall(function()
    local allocator = make_allocator(api)
    local function drop_result()
        assert(allocator.allocate(64, format) ~= nil)
    end
    drop_result()
    collectgarbage("stop")
    return allocator.allocate(64, format), allocator
end)
ffi.new = ffi_new
collectgarbage("restart")
assert(read_ok and next_result ~= nil, tostring(next_result))
local in_flight = gc_during_result.block_stats()[256]
assert(in_flight.fresh_allocations == 2 and in_flight.peak_live_blocks == 2,
    "pool accounting skipped a live block while reading the CUDA result")

local trim = make_allocator(api)
local live = trim.allocate(700, format)
local dropped = trim.allocate(400, format)
live[12] = 42
assert(dropped ~= nil)
collectgarbage("stop")
dropped = nil
local before_sync = synchronizations
trim.empty_cache()
assert(synchronizations == before_sync and trim.stats().allocated_bytes == 1536,
    "trimming an empty pool should neither synchronize nor collect Lua garbage")
memory.collect()
local before = trim.stats()
assert(before.cached_bytes == 512 and before.allocated_bytes == 1024)
assert(before.peak_reserved_bytes == 1536)
local before_freed = freed
fail_synchronization = true
assert(not pcall(trim.empty_cache))
fail_synchronization = false
assert(freed == before_freed and trim.stats().reserved_bytes == before.reserved_bytes,
    "a failed synchronization must leave the cache intact")
before_sync = synchronizations
trim.empty_cache()
local after = trim.stats()
assert(synchronizations == before_sync + 1 and synchronized_at_free == synchronizations)
assert(after.allocated_bytes == before.allocated_bytes and after.reserved_bytes == before.allocated_bytes)
assert(after.cached_bytes == 0 and after.peak_allocated_bytes == before.peak_allocated_bytes)
assert(after.requested_bytes == 700 and after.peak_requested_bytes == before.peak_requested_bytes)
assert(after.peak_reserved_bytes == before.peak_reserved_bytes)
assert(after.pressure_retries == before.pressure_retries and live[12] == 42)
local trim_blocks = trim.block_stats()
assert(trim_blocks[512].fresh_allocations == 1 and trim_blocks[512].cached_blocks == 0
    and trim_blocks[512].peak_live_blocks == 1)
assert(trim_blocks[1024].live_blocks == 1)
trim.empty_cache()
assert(synchronizations == before_sync + 1 and live[12] == 42)
live = nil
memory.collect()
trim.empty_cache()
assert(trim.stats().reserved_bytes == 0 and trim.stats().peak_allocated_bytes == before.peak_allocated_bytes)

local large_bins = make_allocator(api)
local mib = 1024 * 1024
local function recycle_large_block()
    local block = large_bins.allocate(3 * mib, format)
    block[0] = 42
    return tostring(block)
end
local large_address = recycle_large_block()
memory.collect()
local reused_large = large_bins.allocate(3 * mib - 4, format)
local next_large = large_bins.allocate(3 * mib + 4, format)
assert(tostring(reused_large) == large_address and reused_large[0] == 42)
assert(large_bins.stats().allocated_bytes == 6.5 * mib)
assert(large_bins.stats().requested_bytes == 6 * mib)
assert(large_bins.block_stats()[3 * mib].fresh_allocations == 1)
reused_large, next_large = nil, nil
memory.collect()
large_bins.empty_cache()
assert(large_bins.stats().reserved_bytes == 0)

local allocations, releases = {}, {}
local observed = make_allocator(api, {
    allocate = function(bytes, capacity, requested, allocated, reserved)
        allocations[#allocations + 1] = { bytes, capacity, requested, allocated, reserved }
        return #allocations
    end,
    release = function(origin, bytes, capacity)
        releases[#releases + 1] = { origin, bytes, capacity }
    end,
})
local function observe_request(bytes)
    return tostring(observed.allocate(bytes, format))
end
local original_address = observe_request(64)
memory.collect()
assert(observe_request(100) == original_address)
memory.collect()
assert(#allocations == 2 and #releases == 2)
assert(table.concat(allocations[1], ",") == "64,256,64,256,256")
assert(table.concat(allocations[2], ",") == "100,256,100,256,256")
assert(table.concat(releases[1], ",") == "1,64,256" and table.concat(releases[2], ",") == "2,100,256")
observed.empty_cache()
assert(observed.stats().reserved_bytes == 0)
print("PASS CUDA allocator reuse, pressure recovery, GC timing, accounting, and synchronized cache trim (mock runtime)")
