-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local clock = require("benchmarks.clock")
local api = require("snowmoon.backend.cuda.runtime").load()

local batch = tonumber(arg[1])
assert(batch == 1 or batch == 16, "expected batch 1 or 16")
local policy = arg[2] or "auto"
assert(policy == "auto" or policy == "scope", "expected auto or scope")
local pilot = arg[3] == "pilot"
local phases = arg[3] == "phases" or arg[3] == "single-use-phases"
assert(arg[3] == nil or pilot or phases or arg[3] == "full", "expected pilot, full, phases, or single-use-phases")
local implementation = arg[4] or "direct"
assert(implementation == "direct" or implementation == "grouped", "expected direct or grouped")
if implementation == "grouped" then
    require("snowmoon.ops.primitives.depthwise2d").eligible = function() return false end
end
local warmup, measured = pilot and 4 or 12, pilot and 8 or 30
local side, channels, device = 56, 64, "cuda"
local values = {}
for i = 1, batch * side * side * channels do values[i] = ((i * 13) % 127 - 63) / 64 end
local input = sm.tensor(values, { batch, side, side, channels }, { device = device, requires_grad = true })
values = nil
local depthwise = sm.nn.Conv2d(channels, channels, 3, { groups = channels, padding = 1, bias = false, seed = 29, device = device })
local pointwise = sm.nn.Conv2d(channels, channels, 1, { bias = false, seed = 31, device = device })
local optimizer = sm.optim.SGD({ depthwise.weight, pointwise.weight }, { lr = 0.001 })
local relu = sm.nn.ReLU()

local function sync()
    api.check(api.cudart.cudaDeviceSynchronize(), "synchronize depthwise benchmark")
end

local function update()
    input:zero_grad()
    optimizer:zero_grad()
    local output = pointwise(relu(depthwise(input)))
    local loss = (output * output):sum() / output:numel()
    loss:backward()
    optimizer:step()
    return loss
end

local step = policy == "scope" and function() return sm.memory.scope(update) end or update
if phases then
    for _ = 1, 4 do step() end
    input:zero_grad()
    optimizer:zero_grad()
    local function measure(name)
        sync()
        local before = sm.memory.stats()
        sm.memory.scope(function() end)
        local after = sm.memory.stats()
        print(("snowmoon batch %d | %s | %s | allocated_before_gc %.2f MiB | live_after_gc %.2f MiB | reserved %.2f MiB")
            :format(batch, arg[3], name, before.allocated_bytes / 2^20, after.allocated_bytes / 2^20,
                after.reserved_bytes / 2^20))
    end
    local function inspect()
        measure("start")
        local output = pointwise(relu(depthwise(input)))
        local loss = (output * output):sum() / output:numel()
        output = nil
        measure("after forward")
        loss:backward()
        measure("after backward")
        optimizer:step()
        measure("after optimizer with loss held")
        loss = nil
        measure("after releasing loss")
    end
    if arg[3] == "single-use-phases" then
        require("snowmoon.autograd.tape").single_use({ input, depthwise.weight, pointwise.weight }, inspect)
    else
        inspect()
    end
    return
end
local initial = step():get()
local first = sm.memory.stats()
print(("snowmoon batch %d policy %s | first_peak_allocated_bytes %.0f | first_peak_reserved_bytes %.0f")
    :format(batch, policy, first.peak_allocated_bytes, first.peak_reserved_bytes))
for _ = 2, warmup do step() end
sync()
local timings, last = {}, nil
for i = 1, measured do
    local begin = clock()
    last = step()
    sync()
    timings[i] = clock() - begin
end
table.sort(timings)
local stats = sm.memory.stats()
local bins = require("snowmoon.backend.cuda.device").block_stats()
local largest, blocks = 0, 0
for capacity, bin in pairs(bins) do
    largest, blocks = math.max(largest, capacity), blocks + bin.fresh_allocations
end
print(("snowmoon batch %d policy %s %s | loss %.9g %.9g | p50_ms %.4f | p95_ms %.4f"
    .. " | peak_allocated_bytes %.0f | peak_reserved_bytes %.0f | largest_block_bytes %.0f | fresh_blocks %d")
    :format(batch, policy, implementation, initial, last:get(), (timings[measured / 2] + timings[measured / 2 + 1]) / 2,
        timings[math.ceil(measured * 0.95)], stats.peak_allocated_bytes, stats.peak_reserved_bytes, largest, blocks))
