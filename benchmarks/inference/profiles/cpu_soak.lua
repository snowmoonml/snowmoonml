-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local clock = require("benchmarks.clock")
local json = require("snowmoon.core.json")
local memory = require("snowmoon.core.memory")

local checkpoint, duration, policy, cache_mode = unpack(arg)
duration = tonumber(duration)
cache_mode = cache_mode or "fresh"
assert(checkpoint and duration and duration > 0 and (policy == "auto" or policy == "boundary"),
    "usage: cpu_soak.lua CHECKPOINT SECONDS auto|boundary [fresh|fresh-fixed|reuse-fixed]")
assert(cache_mode == "fresh" or cache_mode == "fresh-fixed" or cache_mode == "reuse-fixed", "unknown cache mode")
local shapes = { { 64, 32 }, { 256, 32 }, { 512, 64 }, { 128, 48 } }
local capacity = 0
for _, shape in ipairs(shapes) do capacity = math.max(capacity, shape[1] + shape[2]) end

local function report(row)
    print(json.encode(row))
    io.flush()
end

local started = clock()
local model = build(checkpoint, capacity, "cpu", false, false, nil, "135m"):eval()
memory.collect()
report({ stage = "load", load_ms = clock() - started, memory = sm.memory.stats("cpu"), cache_mode = cache_mode })

local requests = {}
for i, shape in ipairs(shapes) do
    local ids = {}
    for j = 1, shape[1] do ids[j] = (j * 503) % model.architecture.vocabulary + 1 end
    requests[i] = { context = shape[1], generated = shape[2], ids = sm.indices(ids, { 1, shape[1] }) }
end

local reusable = cache_mode == "reuse-fixed" and model:new_cache(1, capacity, true) or nil
local function run(request)
    local cache_capacity = cache_mode == "fresh" and request.context + request.generated or capacity
    local cache = reusable or model:new_cache(1, cache_capacity, true)
    if reusable then
        for _, layer in ipairs(cache) do layer:reset() end
    end
    sm.memory.reset_peak("cpu")
    local start = clock()
    local token = model:prefill(request.ids, cache, 256):argmax(2, true)
    local first = clock()
    local prefill = sm.memory.stats("cpu")
    sm.memory.reset_peak("cpu")
    local checksum, intervals = tonumber(token:get(1, 1)), {}
    local previous = first
    for i = 2, request.generated do
        token = model:decode_last(token, cache):argmax(2, true)
        checksum = (checksum * 257 + tonumber(token:get(1, 1))) % 2147483647
        local now = clock()
        intervals[#intervals + 1], previous = now - previous, now
    end
    return { context = request.context, generated = request.generated, cache_capacity = cache_capacity,
        ttft_ms = first - start,
        decode_ms = previous - first, token_intervals_ms = intervals, checksum = checksum,
        prefill = prefill, decode = sm.memory.stats("cpu") }
end

for _, request in ipairs(requests) do run(request) end
-- Dropping a KV cache invalidates its weak-key state before its tensor views
-- and their storage become collectible.
memory.collect()
memory.collect()
local baseline = sm.memory.stats("cpu")
report({ stage = "warm", memory = baseline, lua_heap_kib = collectgarbage("count") })
local reference, trial = {}, 0
local begin = clock()
repeat
    trial = trial + 1
    local key = (trial - 1) % #requests + 1
    local row = run(requests[key])
    reference[key] = reference[key] or row.checksum
    assert(reference[key] == row.checksum, "continuation changed")
    local boundary_start = clock()
    if policy == "boundary" then memory.collect() end
    row.boundary_ms = clock() - boundary_start
    row.trial, row.elapsed_ms = trial, clock() - begin
    row.between_requests = sm.memory.stats("cpu")
    row.lua_heap_kib = collectgarbage("count")
    report(row)
until clock() - begin >= duration * 1000 and trial % #requests == 0

memory.collect()
memory.collect()
local settled = sm.memory.stats("cpu")
report({ stage = "settled", elapsed_ms = clock() - begin, memory = settled,
    lua_heap_kib = collectgarbage("count") })
assert(settled.allocated_bytes <= baseline.allocated_bytes, "retained CPU tensor bytes after final collection")
if reusable then
    reusable = nil
    memory.collect()
    memory.collect()
    report({ stage = "cache-released", memory = sm.memory.stats("cpu") })
end
