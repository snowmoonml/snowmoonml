-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")
local compiler = require("snowmoon.backend.cuda.compiler")
local tensor = require("snowmoon.core.tensor")

local default = sm.cuda.default_stream()
assert(sm.cuda.current_stream() == default)
check.fails("default CUDA stream cannot be closed", function() default:close() end)
if arg[1] ~= "cuda" then
    print("PASS CUDA default stream access without CUDA initialization")
    return
end

local first, second = sm.cuda.Stream(), sm.cuda.Stream()
local options = { device = "cuda" }
local function copy(values, shape) return sm.tensor(values, shape, options) end

local worker = coroutine.create(function()
    first:scope(function()
        assert(sm.cuda.current_stream() == first)
        coroutine.yield()
        assert(sm.cuda.current_stream() == first)
    end)
    assert(sm.cuda.current_stream() == default)
end)
assert(coroutine.resume(worker))
assert(sm.cuda.current_stream() == default)
check.fails("cannot close a scoped CUDA stream", function() first:close() end)
assert(coroutine.resume(worker))
first:scope(function()
    second:scope(function() assert(sm.cuda.current_stream() == second) end)
    assert(sm.cuda.current_stream() == first)
end)
check.fails("scope failure", function()
    first:scope(function() error("scope failure") end)
end)
assert(sm.cuda.current_stream() == default)

local produced = sm.cuda.Event()
check.fails("recorded before waiting", function() first:wait_event(produced) end)
local x = copy({ 1, 2, 3, 4 }, { 2, 2 })
produced:record()
first:wait_event(produced)
local y = first:scope(function()
    local bias = copy({ 2, -1, 4, 3 }, { 2, 2 }) -- host to device on the active stream
    local result = x:matmul(x:transpose(1, 2)) + bias
    produced:record()
    return result
end)
second:wait_event(produced)
local result = second:scope(function()
    local copy_on_second = y:clone() -- device-to-device copy
    assert(copy_on_second:get(1, 1) == 7) -- host read of side-stream work
    return copy_on_second * 2
end)
default:wait_stream(second)
check.tensor(result, { 2, 2 }, { 14, 20, 30, 56 }, 0)
assert(second:query())

local graph = first:scope(function()
    return sm.cuda.graph(function(a) return a * 2 + 1 end, { x })
end)
check.fails("capture owner stream", function() graph:replay(x) end)
local replayed = first:scope(graph.replay, graph, x)
default:wait_stream(first)
check.tensor(replayed, { 2, 2 }, { 3, 5, 7, 9 }, 0)

local function training(seed)
    local model = sm.nn.Linear(2, 2, seed, "cuda")
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.01 })
    local targets = copy({ 1, 5, 2, -1 }, { 2, 2 })
    return model, function()
        optimizer:zero_grad()
        local error_value = model(x) - targets
        local loss = (error_value * error_value):mean()
        loss:backward()
        optimizer:step()
    end
end
local reference_a, step_reference_a = training(17)
local reference_b, step_reference_b = training(23)
local model_a, step_a = training(17)
local model_b, step_b = training(23)
for _ = 1, 4 do step_reference_a(); step_reference_b() end
first:wait_stream(default)
second:wait_stream(default)
for _ = 1, 4 do
    first:scope(step_a)
    second:scope(step_b)
end
default:wait_stream(first)
default:wait_stream(second)
assert((model_a.weight - reference_a.weight):abs():max():get() < 1e-6)
assert((model_b.weight - reference_b.weight):abs():max():get() < 1e-6)

-- The kernel uses only one block, so an independent stream can do work
-- during this bounded delay. Drop the source before the read has finished.
ffi.cdef[[
typedef struct { const float *input; float *output; unsigned long long cycles; } sm_stream_probe;
]]
local probe = compiler.specialized_enqueue([[
struct Args { const float *input; float *output; unsigned long long cycles; };
extern "C" __global__ void sm_stream_probe(Args args) {
    if (threadIdx.x != 0) return;
    const unsigned long long start = clock64();
    while (clock64() - start < args.cycles) {}
    args.output[0] = args.input[0] + 1;
}
]])
local observation = sm.zeros({ 1 }, options)
local fast_observation = sm.zeros({ 1 }, options)
local fast_input = sm.full({ 1 }, 6, options)
local function launch(source, destination, cycles)
    local from, to = tensor.state(source), tensor.state(destination)
    local args = ffi.new("sm_stream_probe[1]", {{
        input = from.buffer.data, output = to.buffer.data, cycles = cycles,
    }})
    probe("sm_stream_probe", 1, args, to, from)
end

launch(fast_input, fast_observation, 0) -- compile and initialize the kernel in advance
local start, finish = sm.cuda.Event({ timing = true }), sm.cuda.Event({ timing = true })
start:record()
first:wait_event(start)
second:wait_event(start)
first:scope(function()
    local temporary = sm.full({ 8192 }, 41, options)
    launch(temporary, observation, 100000000)
    finish:record()
end)
collectgarbage("collect")
collectgarbage("collect")
assert(sm.memory.stats().pending_bytes >= 8192 * 4, "retired source skipped the stream quarantine")
second:scope(function()
    launch(fast_input, fast_observation, 0)
    produced:record()
end)
produced:synchronize()
local overlapped = not finish:query()
local competing = sm.zeros({ 8192 }, options)
finish:synchronize()
assert(start:elapsed_time(finish) >= 0)
assert(observation:get(1) == 42 and fast_observation:get(1) == 7 and competing:get(1) == 0)

graph:close()
first:close()
second:close()
check.fails("closed", function() second:query() end)
produced:close()
check.fails("closed", function() produced:query() end)
start:close()
finish:close()
sm.cuda.synchronize()
print(("PASS CUDA stream scopes, event handoffs, side cuBLAS, graph ownership, and buffer retirement; overlap observed %s")
    :format(tostring(overlapped)))
