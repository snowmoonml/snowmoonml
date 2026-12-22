-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local random = require("snowmoon.core.random")(1729)
local ffi = require("ffi")
local baseline_path, device = arg[1], arg[2] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

ffi.cdef[[
    struct snowmoon_performance_timespec { long sec, nsec; };
    int clock_gettime(int clock, struct snowmoon_performance_timespec *time);
]]
local monotonic = assert(({ Linux = 1, OSX = 6 })[ffi.os], "expected Linux or macOS")
local clock = ffi.new("struct snowmoon_performance_timespec[1]")
local function milliseconds()
    assert(ffi.C.clock_gettime(monotonic, clock) == 0, "could not read the monotonic clock")
    return tonumber(clock[0].sec) * 1000 + tonumber(clock[0].nsec) / 1e6
end

local cuda = device == "cuda" and require("snowmoon.backend.cuda.runtime").load()
local function synchronize()
    if cuda then cuda.check(cuda.cudart.cudaDeviceSynchronize(), "benchmark synchronization") end
end

local function tensor(rows, columns)
    local data = {}
    for i = 1, rows * columns do data[i] = random() end
    return sm.tensor(data, { rows, columns }, { device = device })
end

local matrix = tensor(128, 128)
local logits = tensor(64, 128)
local model = TinyGPT(65, 16, 32, 4, device)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.003 })
local data, labels = {}, {}
for i = 1, 32 do
    data[i], labels[i] = i, i + 1
end
local inputs = sm.indices(data, { 2, 16 }, { device = device })
local targets = sm.indices(labels, nil, { device = device })
local function gpt_step()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(model(inputs):reshape({ 32, 65 }), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge)
    loss:backward()
    optimizer:step()
end

local baseline, seen = {}, {}
if baseline_path and baseline_path ~= "" then
    local file = assert(io.open(baseline_path, "r"))
    for line in file:lines() do
        local name, value = line:match("^(%S+)%s+(%S+)$")
        value = tonumber(value)
        assert(name and value and value > 0 and value < math.huge and not baseline[name], "invalid baseline entry")
        baseline[name] = value
    end
    file:close()
end

local function sample_median(repetitions, operation)
    local samples = {}
    for sample = 1, 7 do
        sm.memory.scope(function() end)
        synchronize()
        local start = milliseconds()
        for _ = 1, repetitions do operation() end
        synchronize()
        samples[sample] = (milliseconds() - start) / repetitions
    end
    table.sort(samples)
    return samples[4]
end

local function measure(workload, repetitions, operation)
    local name = workload .. "_" .. device .. "_ms"
    for _ = 1, 10 do operation() end
    local elapsed = sample_median(repetitions, operation)
    print(("%s %.6f"):format(name, elapsed))
    if baseline_path and baseline_path ~= "" then
        local expected = assert(baseline[name], "missing baseline for " .. name)
        if elapsed > expected * 1.20 then
            local repeat_elapsed = sample_median(repetitions, operation)
            io.stderr:write(("%s repeat %.6f ms\n"):format(name, repeat_elapsed))
            assert(repeat_elapsed <= expected * 1.20,
                ("%s took %.3f and %.3f ms, over 120%% of baseline %.3f ms")
                    :format(name, elapsed, repeat_elapsed, expected))
        end
    end
    seen[name] = true
end

measure("matmul_128", 20, function() return matrix:matmul(matrix) end)
measure("softmax_64x128", 100, function() return sm.nn.softmax(logits) end)
measure("tiny_gpt_training", 15, gpt_step)
for name in pairs(baseline) do assert(seen[name], "unknown baseline entry " .. name) end
