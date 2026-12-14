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
