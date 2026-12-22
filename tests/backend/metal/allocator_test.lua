-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local allocator = require("snowmoon.backend.metal.allocator")
local check = require("tests.check")

local function fake(initial, options)
    local device = { bytes = initial, attempts = 0, collections = 0, waits = 0, frees = 0 }
    options = options or {}
    device.allocated = function() return device.bytes end
    device.collect = function()
        device.collections = device.collections + 1
        device.bytes = math.max(0, device.bytes - (options.collected or 0))
    end
    device.synchronize = function()
        device.waits = device.waits + 1
        device.bytes = math.max(0, device.bytes - (options.retained or 0))
    end
    device.allocate = function(request)
        device.attempts = device.attempts + 1
        if options.fail and device.attempts <= options.fail then return nil, "mock Metal allocation failed" end
        local charge = request + (options.padding or 0)
        device.bytes = device.bytes + charge
        return { bytes = charge }, "buffer contents"
    end
    device.release = function(buffer)
        device.frees = device.frees + 1
        device.bytes = device.bytes - buffer.bytes
    end
    return device
end

local stopped = fake(20)
local limit = allocator.new(stopped, 100)
check.fails("Metal memory limit exceeded", function() limit.allocate(101) end)
assert(stopped.attempts == 0 and stopped.collections == 0 and stopped.waits == 0)
assert(limit.stats().memory_limit_bytes == 100 and limit.stats().limit_rejections == 1)

local retained = fake(95, { collected = 10, retained = 15 })
local recovered = allocator.new(retained, 100)
local buffer, contents = recovered.allocate(25)
assert(buffer.bytes == 25 and contents == "buffer contents")
assert(retained.collections == 1 and retained.waits == 1 and retained.attempts == 1)
local stats = recovered.stats()
assert(stats.driver_allocated_bytes == 95 and stats.peak_driver_allocated_bytes == 95)
assert(stats.pressure_collections == 1 and stats.limit_rejections == 0)

local rounded = fake(60, { padding = 16 })
local budget = allocator.new(rounded, 100)
check.fails("Metal memory limit exceeded", function() budget.allocate(32) end)
assert(rounded.attempts == 2 and rounded.frees == 2 and rounded.waits == 1 and rounded.bytes == 60)
assert(budget.stats().peak_driver_allocated_bytes == 108)

local out_of_memory = fake(10, { fail = 2 })
local retry = allocator.new(out_of_memory, 100)
check.fails("mock Metal allocation failed", function() retry.allocate(5) end)
assert(out_of_memory.attempts == 2 and out_of_memory.collections == 1 and out_of_memory.waits == 1)

local adjustable = fake(80, { collected = 5 })
local configured = allocator.new(adjustable, 100)
check.fails("below the current footprint", function() configured.set_limit(50) end)
assert(configured.stats().memory_limit_bytes == 100)
configured.set_limit(76)
assert(configured.stats().memory_limit_bytes == 76)
configured.set_limit(nil)
assert(configured.stats().memory_limit_bytes == 100)
print("PASS Metal allocation policy with a mock device")
