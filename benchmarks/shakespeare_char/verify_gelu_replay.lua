-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")
local replay = require("benchmarks.shakespeare_char.gelu_replay")
local data_from = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")

local corpus, output, mode = assert(arg[1]), assert(arg[2]), assert(arg[3])
assert(mode == "baseline" or mode == "replay", "expected baseline or replay")
local device = arg[4] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
io.stdout:setvbuf("line")
local config = { layers = 6, width = 24, heads = 6, context = 16, dropout = 0.2 }
local steps, batch, microbatch = 6, 8, 2
local now, synchronize
if device == "cuda" then
    config.width, config.context, config.matmul_precision = 384, 256, "bfloat16"
    steps, batch, microbatch = 32, 64, 8
    local ffi = require("ffi")
    local api = require("snowmoon.backend.cuda.runtime").load()
    ffi.cdef[[
        struct sm_gelu_replay_timespec { long sec, nsec; };
        int clock_gettime(int clock, struct sm_gelu_replay_timespec *time);
    ]]
    local clock = ffi.new("struct sm_gelu_replay_timespec[1]")
    now = function()
        assert(ffi.C.clock_gettime(1, clock) == 0, "could not read the monotonic clock")
        return tonumber(clock[0].sec) + tonumber(clock[0].nsec) / 1e9
    end
    synchronize = function() api.check(api.cudart.cudaDeviceSynchronize(), "finish training update") end
end

local run = training(data_from(corpus), config, device, batch, microbatch)
local live_peak, observations = 0, setmetatable({}, { __mode = "v" })
local seen = 0
local function observe(value)
    seen = seen + 1
    observations[seen] = value
    return value
end
if mode == "replay" then
    replay.install(run.model, device == "cpu" and observe or nil)
elseif device == "cpu" then
    for _, block in ipairs(run.model.blocks) do
        local activate = block.activate
        block.activate = function(input) return observe(activate(input)) end
    end
end

local matmuls = 0

-- Collect at this boundary only on CPU to measure graph retention. The CUDA
-- benchmark keeps its regular schedule and reports allocator peaks separately.
if device == "cpu" then
    tensor.bind("matmul", function(...)
        matmuls = matmuls + 1
        return sm.matmul(...)
    end)
    local backpropagate = run.backward
    run.backward = function(loss)
        memory.collect()
        local bytes = 0
        for _, value in pairs(observations) do bytes = bytes + value:numel() * 4 end
        live_peak = math.max(live_peak, bytes)
        return backpropagate(loss)
    end
end

print(("Validation 0 %.17g"):format(run:validation(2)))
local elapsed = 0
if synchronize then synchronize() end
for step = 1, steps do
    local start = now and now()
    local loss, norm, rate = run:update()
    if start then
        synchronize()
        elapsed = elapsed + now() - start
    end
    print(("Step %d %.17g %.17g %.17g"):format(step, loss, norm, rate))
end
print(("Validation %d %.17g"):format(steps, run:validation(2)))
if device == "cpu" then
    local expected = mode == "baseline" and config.layers * microbatch * config.context * 4 * config.width * 4 or 0
    assert(live_peak == expected, "unexpected retained GELU storage")
    print(("Matmuls %d\nLive GELU output bytes before backward %d"):format(matmuls, live_peak))
else
    local stats = sm.memory.stats()
    print(("Training tokens/sec %.1f"):format(steps * batch * config.context / elapsed))
    print(("CUDA peak allocated %d reserved %d bytes"):format(stats.peak_allocated_bytes, stats.peak_reserved_bytes))
end
run:save(output)
