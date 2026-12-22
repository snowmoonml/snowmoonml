-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local matmul = require("snowmoon.backend.cuda.matmul")
local runtime = require("snowmoon.backend.cuda.runtime").load()
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local candidate = require("benchmarks.shakespeare_char.tiled_attention")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local dataset = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))

local function alias(state)
    return tensor.alias(state, state.shape, state.strides, state.offset, state.count)
end

registry.define{
    name = "benchmark_capture_attention_gradient", arity = 1, parameters = 1, internal = true, view = true,
    shape = function(inputs, snapshot) return { shape = inputs[1].shape, snapshot = snapshot } end,
    forward = { cuda = alias },
    backward = function(gradient, node)
        node.plan.snapshot.upstream = gradient:to("cuda")
        return gradient
    end,
}

local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337,
    matmul_precision = "bfloat16" }
local run = training(dataset, config, "cuda", 64, 8)
-- Reproduce the eager weights immediately before the largest recorded one-pass loss drift.
local update = 92
for _ = 1, update - 1 do run:update() end

local snapshots = {}
for _, layer in ipairs({ 1, #run.model.blocks }) do
    local attention = run.model.blocks[layer].attention
    local eager = attention._scaled_attention
    local snapshot = { layer = layer, eager = eager }
    snapshots[#snapshots + 1] = snapshot
    attention._scaled_attention = function(...)
        snapshot.arguments = { ... }
        return registry.call("benchmark_capture_attention_gradient", eager(...), snapshot)
    end
end
for _, parameter in ipairs(run.parameters) do parameter:zero_grad() end
sm.memory.scope(run.train_microbatch, run)
assert(run.step == update - 1)
print(("Captured | update %d | first microbatch | %d layers"):format(update, #snapshots))

local function probe(snapshot)
    local arguments = assert(snapshot.arguments)
    local upstream = assert(snapshot.upstream)
    local leaves = {}
    for i = 1, 3 do
        leaves[i] = alias(tensor.state(arguments[i])):requires_grad_()
        arguments[i] = leaves[i]
    end
    local function calculate(operation, keep)
        local output = operation(unpack(arguments))
        output:backward(upstream)
        local result = keep and { output, leaves[1].grad, leaves[2].grad, leaves[3].grad }
        for _, leaf in ipairs(leaves) do leaf:zero_grad() end
        return result
    end
    local function step(operation, bf16, keep)
        if bf16 then return sm.memory.scope(matmul.with_fast_bfloat16, tape.single_use, leaves, calculate, operation, keep) end
        return sm.memory.scope(tape.single_use, leaves, calculate, operation, keep)
    end
    local function relative(reference, output)
        local delta = reference - output
        return math.sqrt((delta * delta):sum():get() / (reference * reference):sum():get())
    end
    local fp32 = step(snapshot.eager, false, true)
    local eager = step(snapshot.eager, true, true)
    local shortcut = step(candidate.attention, true, true)
    local direct = step(candidate.with_row_sum, true, true)
    local repeat_direct = step(candidate.with_row_sum, true, true)
    local improved = true
    for index, name in ipairs({ "output", "dq", "dk", "dv" }) do
        local before, after = relative(eager[index], shortcut[index]), relative(eager[index], direct[index])
        local reference = relative(fp32[index], eager[index])
        print(("Gradient | layer %d | %s | eager vs FP32 %.8g | shortcut vs eager %.8g | row sum vs eager %.8g")
            :format(snapshot.layer, name, reference, before, after))
        assert((direct[index] - repeat_direct[index]):abs():max():get() == 0, "row sum must replay exactly")
        if name == "dq" or name == "dk" then
            improved = improved and after < before * 0.5
        else
            assert((shortcut[index] - direct[index]):abs():max():get() == 0, name .. " changed in the row-sum experiment")
        end
    end

    if snapshot.layer ~= 1 then return improved end
    ffi.cdef[[
    struct sm_tiled_clock { long seconds, nanoseconds; };
    int clock_gettime(int clock, struct sm_tiled_clock *time);
    ]]
    local clock = ffi.new("struct sm_tiled_clock[1]")
    local function now()
        assert(ffi.C.clock_gettime(1, clock) == 0)
        return tonumber(clock[0].seconds) + tonumber(clock[0].nanoseconds) / 1e9
    end
    local function benchmark(operation, name)
        for _ = 1, 4 do step(operation, true, false) end
        runtime.check(runtime.cudart.cudaDeviceSynchronize(), "warm up row-sum probe")
        local start, rounds = now(), 24
        for _ = 1, rounds do step(operation, true, false) end
        runtime.check(runtime.cudart.cudaDeviceSynchronize(), "finish row-sum probe")
        print(("Timing | %s | %.4f ms forward and backward"):format(name, (now() - start) * 1000 / rounds))
    end
    benchmark(candidate.attention, "shortcut")
    benchmark(candidate.with_row_sum, "direct row sum")
    benchmark(candidate.with_row_sum, "direct row sum")
    benchmark(candidate.attention, "shortcut")
    return improved
end

local passed = true
for _, snapshot in ipairs(snapshots) do
    local improved = probe(snapshot)
    passed = passed and improved
end
assert(passed, "the direct row sum must halve dQ and dK error against eager in both frozen layers")
print("PASS frozen layer comparisons, exact row-sum replay, unchanged output and dV")
