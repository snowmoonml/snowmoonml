local ffi = require("ffi")
local make_allocator = require("snowmoon.backend.cuda.allocator")

local pending, freed, fail_once = {}, 0, false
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
    return 0
end
function api.cudart.cudaGetLastError() return 2 end

local cache = make_allocator(api)
local format = ffi.typeof("float *")
local first = cache.allocate(64, format)
local address = tostring(first)
assert(cache.stats().allocated_bytes == 256)
first = nil
collectgarbage("collect")
assert(cache.stats().allocated_bytes == 0 and cache.stats().cached_bytes == 256)
local reused = cache.allocate(100, format)
assert(tostring(reused) == address and cache.stats().reserved_bytes == 256)
reused = nil

fail_once = true
local large = cache.allocate(2000, format)
local stats = cache.stats()
assert(large ~= nil and freed == 1 and stats.pressure_retries == 1)
assert(stats.allocated_bytes == 2048 and stats.reserved_bytes == 2048 and stats.cached_bytes == 0)
print("PASS CUDA allocator reuse, GC pressure recovery, and accounting (mock runtime)")
