-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Preload with LuaJIT -l before running the Shakespeare training script.
local sm = require("snowmoon")
local memory = require("snowmoon.core.memory")
local module = "examples.tiny_gpt.shakespeare_char_training"
local create = require(module)
local collect = memory.collect
local clock
local collections, collection_ms = 0, 0

local limit_mib = os.getenv("SNOWMOON_BENCH_POOL_LIMIT_MIB")
if limit_mib then sm.memory.set_limit(assert(tonumber(limit_mib)) * 2^20) end

memory.collect = function()
    if not clock then return collect() end
    local start = clock()
    collect()
    collections = collections + 1
    collection_ms = collection_ms + clock() - start
end

local function difference(a, b, key)
    if a[key] ~= nil and b[key] ~= nil then return tostring(b[key] - a[key]) end
    return "unavailable"
end

package.loaded[module] = function(data, config, device, batch, microbatch)
    assert(device == "cuda", "pressure report requires CUDA")
    local run = create(data, config, device, batch, microbatch)
    local update = run.update
    function run:update(...)
        clock = clock or require("benchmarks.clock")
        local cpu_collections, cpu_ms = collections, collection_ms
        local before = sm.memory.stats()
        local start = clock()
        local loss, norm, rate = update(self, ...)
        local elapsed = clock() - start
        local after = sm.memory.stats()
        print(("Pressure | update %d | submit_ms %.3f | explicit_gc %d | explicit_gc_ms %.3f"
            .. " | cuda_allocs %s | cuda_frees %s | retries %s | proactive_gc %s | pool_peak_mib %.2f")
            :format(self.step, elapsed, collections - cpu_collections, collection_ms - cpu_ms,
                difference(before, after, "device_allocations"), difference(before, after, "device_frees"),
                difference(before, after, "pressure_retries"), difference(before, after, "proactive_collections"),
                after.peak_reserved_bytes / 2^20))
        return loss, norm, rate
    end
    return run
end
