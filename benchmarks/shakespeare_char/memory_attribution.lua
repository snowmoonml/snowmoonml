-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.device")
local memory = require("snowmoon.core.memory")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local load_data = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")

local mode = arg[2] or "scheduled"
assert(mode == "scheduled" or mode == "collect", "expected scheduled or collect")
local steps, evaluations, batch, microbatch = 4, 8, 64, 8
local sample_microbatch = 4
local allocate = cuda.allocate
local allocations = setmetatable({}, { __mode = "k" })
local region = "setup"
cuda.allocate = function(bytes, pointer_type)
    local pointer = allocate(bytes, pointer_type)
    if pointer then allocations[pointer] = { bytes = bytes, region = region } end
    return pointer
end

local record = tape.record
tape.record = function(definition, result, ...)
    record(definition, result, ...)
    if region == "attention" and not definition.view then
        local allocation = allocations[tensor.state(result).buffer.data]
        if allocation and allocation.region == "attention" then allocation.operation = definition.name end
    end
end

local profile = {}
function profile.wrap(name, fn)
    return function(...)
        local previous = region
        region = name
        local result = fn(...)
        region = previous
        return result
    end
end

local function snapshot(stage, origins)
    local stats = cuda.stats()
    local groups, bytes = {}, 0
    local attention_buckets = stage == "end of forward after collection" and {} or nil
    if origins then
        for _, allocation in pairs(allocations) do
            local name = allocation.region
            groups[name] = (groups[name] or 0) + allocation.bytes
            bytes = bytes + allocation.bytes
            if attention_buckets and name == "attention" then
                local key = ("%s | %d bytes per request"):format(allocation.operation or "other", allocation.bytes)
                attention_buckets[key] = (attention_buckets[key] or 0) + 1
            end
        end
        assert(bytes == stats.requested_bytes, ("allocation origins at %s total %d of %d bytes")
            :format(stage, bytes, stats.requested_bytes))
    end
    print(("Phase | %s | requested %d | rounding %d | cached %d | reserved %d")
        :format(stage, stats.requested_bytes, stats.allocated_bytes - stats.requested_bytes,
            stats.cached_bytes, stats.reserved_bytes))
    local names = {}
    for name in pairs(groups) do names[#names + 1] = name end
    table.sort(names, function(a, b)
        if groups[a] == groups[b] then return a < b end
        return groups[a] > groups[b]
    end)
    for _, name in ipairs(names) do
        print(("Origin | %s | %s | %d bytes"):format(stage, name, groups[name]))
    end
    if attention_buckets then
        local keys = {}
        for key in pairs(attention_buckets) do keys[#keys + 1] = key end
        table.sort(keys)
        for _, key in ipairs(keys) do
            print(("Attention | %s | %d requests"):format(key, attention_buckets[key]))
        end
    end
end

local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337,
    matmul_precision = "bfloat16", profile = profile }
local run = training(load_data(assert(arg[1])), config, "cuda", batch, microbatch)
region = "validation"
run:validation(evaluations)
region = "training and optimizer"
for _ = 1, steps - 1 do run:update() end

local scope, apply = run.microbatch_scope, run.backward
local current = 0
run.microbatch_scope = function(...)
    current = current + 1
    region = "forward other"
    local loss = scope(...)
    if current == sample_microbatch then snapshot("after the graph is dropped", true) end
    region = "training and optimizer"
    return loss
end

run.backward = function(loss)
    if current ~= sample_microbatch then return apply(loss) end
    snapshot("end of forward")
    if mode == "collect" then
        memory.collect()
        snapshot("end of forward after collection", true)
    end
    region = "backward"
    local collection = 0
    apply(loss, function()
        collection = collection + 1
        local stage = "backward collection " .. collection
        snapshot(stage .. " before")
        memory.collect()
        snapshot(stage .. " after", true)
    end)
    snapshot("end of backward")
    if mode == "collect" then
        memory.collect()
        snapshot("end of backward with graph still reachable", true)
        assert(loss:numel() == 1)
    end
end

local train = run:update()
region = "validation"
local validation = run:validation(evaluations)
cuda.allocate = allocate
tape.record = record
local stats = cuda.stats()
print(("Peak | requested %d | occupied %d | reserved %d")
    :format(stats.peak_requested_bytes, stats.peak_allocated_bytes, stats.peak_reserved_bytes))
print(("Result | %d | %.8f | %.8f"):format(run.step, train, validation))
