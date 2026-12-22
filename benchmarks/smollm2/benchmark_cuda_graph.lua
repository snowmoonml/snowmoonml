-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local clock = require("benchmarks.clock")
local api = require("snowmoon.backend.cuda.runtime").load()

local path = assert(arg[1], "usage: benchmark_cuda_graph.lua MODEL.safetensors [repetitions]")
local repetitions = tonumber(arg[2] or "256")
assert(repetitions and repetitions >= 2 and repetitions % 1 == 0, "expected an integer repetition count")
local device = { device = "cuda" }
local names = { "gate", "up", "down" }

local block = sm.nn.Module(function(self, x)
    return self.down(sm.nn.silu(self.gate(x)) * self.up(x)) + x
end)
sm.checkpoint.with_tensors(path, function(read)
    for _, name in ipairs(names) do
        local weight = read("model.layers.0.mlp." .. name .. "_proj.weight")
        block:register_module(name, sm.nn.quantize_linear(weight, { bits = 8, device = "cuda" }))
    end
end)

local x = sm.rand({ 1, 576 }, sm.random.key(171), device) - 0.5
local y = sm.rand({ 1, 576 }, sm.random.key(313), device) - 0.5
local output = sm.zeros({ 1, 576 }, device)
local into = { output }
local function synchronize()
    api.check(api.cudart.cudaDeviceSynchronize(), "benchmark completion")
end

local compiled = sm.jit(block)
local expected = { block(x), block(y) }
compiled(x)
synchronize()
collectgarbage("collect")
collectgarbage("collect")
local before = sm.memory.stats()
local started = clock()
local graph = sm.cuda.graph(function(input) return block(input) end, { x })
synchronize()
local setup = clock() - started
local after = sm.memory.stats()
for i, input in ipairs({ x, y, x, y }) do
    graph:replay_into(into, input)
    local reference = expected[(i - 1) % 2 + 1]
    assert((output - reference):abs():max():get() < 2e-5, "graph replay differs from eager")
end

local function timed(step)
    synchronize()
    local now = clock()
    for i = 1, repetitions do step(i % 2 == 0 and x or y) end
    synchronize()
    return (clock() - now) / repetitions
end
local steps = {
    function(input) output:copy_(block(input)) end,
    function(input) output:copy_(compiled(input)) end,
    function(input) graph:replay_into(into, input) end,
}
local samples = { {}, {}, {} }
for i = 1, 5 do
    for offset = 0, 2 do
        local index = (i - 1 + offset) % 3 + 1
        samples[index][i] = timed(steps[index])
    end
end
print(("SmolLM2 INT8 MLP | batch 1 | %d native nodes | setup %.3f ms | graph live bytes %+d | reserved bytes %+d")
    :format(graph:node_count(), setup, after.allocated_bytes - before.allocated_bytes,
        after.reserved_bytes - before.reserved_bytes))
for index, name in ipairs({ "eager", "jit", "CUDA graph" }) do
    table.sort(samples[index])
    local ms = samples[index]
    print(("%s | %.3f us median | %.3f to %.3f us"):format(name, 1000 * ms[3], 1000 * ms[1], 1000 * ms[5]))
end
graph:close()
