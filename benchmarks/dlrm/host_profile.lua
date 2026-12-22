-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local cuda = require("snowmoon.backend.cuda.device")
local api = require("snowmoon.backend.cuda.runtime").load()
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")
local random = require("snowmoon.core.random")
local now = require("benchmarks.clock")
local workload = require("benchmarks.dlrm.workload")

local mode, policy, path, trace_snapshot = unpack(arg)
assert(mode == "time" or mode == "lua" or mode == "trace" or mode == "check", "expected time, lua, trace, or check")
assert(policy == "auto" or policy == "collect" or policy == "prefill", "expected auto, collect, or prefill")

local batch = workload.bind(workload.batch(workload.batch_size, random(1729)), workload.batch_size, "cuda")
local model = workload.model("cuda")
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, workload.optimizer)
local warmup, trace_updates = 64, 24
local phases = { "zero_grad", "forward", "backward", "optimizer" }

local function sync()
    api.check(api.cudart.cudaDeviceSynchronize(), "synchronize DLRM host benchmark")
end

local function updates(count, mark)
    local loss
    for _ = 1, count do
        if mark then mark("zero_grad") end
        optimizer:zero_grad()
        if mark then mark("forward") end
        loss = workload.loss(model(batch), batch.labels)
        if mark then mark("backward") end
        loss:backward()
        if mark then mark("optimizer") end
        optimizer:step()
    end
    if mark then mark() end
    return loss
end

local function reserve_blocks()
    local scratch = {}
    -- Hold an extra warmed peak of blocks in each bin before returning them to the pool.
    for bytes, bin in pairs(cuda.block_stats()) do
        for _ = 1, bin.cached_blocks + bin.peak_live_blocks do
            scratch[#scratch + 1] = cuda.allocate(bytes, "float *")
        end
    end
end

updates(warmup)
sync()
if policy ~= "auto" then memory.collect() end
if policy == "prefill" then
    reserve_blocks()
    memory.collect()
end

local function snapshot(pathname, loss, completed)
    local output = assert(io.open(pathname, "wb"))
    local function write(value)
        local state = tensor.state(value:to("cpu"))
        assert(output:write(ffi.string(state.buffer.data, state.count * ffi.sizeof("float"))))
    end
    sm.no_grad(function()
        write(loss)
        local states = optimizer:state_dict().states
        for i, parameter in ipairs(parameters) do
            write(parameter)
            write(parameter.grad)
            local state = states[i]
            assert(state.step == completed, "wrong AdamW step")
            write(state.first)
            write(state.second)
        end
    end)
    assert(output:close())
end

local function time_updates()
    local windows, count = 7, 32
    local samples, before, blocks = {}, cuda.stats(), cuda.block_stats()
    local loss
    for window = 1, windows do
        local start = now()
        loss = updates(count)
        sync()
        samples[window] = (now() - start) / count
    end
    local after, sizes, misses = cuda.stats(), {}, 0
    local bins = cuda.block_stats()
    for size, bin in pairs(bins) do
        local delta = bin.fresh_allocations - (blocks[size] and blocks[size].fresh_allocations or 0)
        if delta > 0 then
            sizes[#sizes + 1], misses = size, misses + delta
            bins[size] = delta
        end
    end
    table.sort(sizes)
    for _, size in ipairs(sizes) do
        print(("misses\t%s\t%d\t%d"):format(policy, size, bins[size]))
    end
    local elapsed_samples = {}
    for i, value in ipairs(samples) do elapsed_samples[i] = ("%.4f"):format(value) end
    table.sort(samples)
    local loss_value = loss:get()
    assert(math.abs(loss_value) < math.huge, "non-finite DLRM loss")
    print(("timing\t%s\t%.4f\t%.4f\t%.4f\t%d\t%d\t%d\t%d\t%d\t%.9g\t%s")
        :format(policy, samples[4], samples[1], samples[7], misses, before.reserved_bytes,
            after.allocated_bytes, after.peak_allocated_bytes, after.peak_reserved_bytes, loss_value,
            table.concat(elapsed_samples, ",")))
    if path then snapshot(path, loss, warmup + windows * count) end
end

local function stack_category(state, frame)
    if state == "G" then return "garbage collection" end
    if state == "J" then return "JIT compilation" end
    if frame:find("/backend/cuda/compiler.lua:enqueue", 1, true) then return "kernel enqueue" end
    if frame:find("/backend/cuda/", 1, true) then return "other CUDA backend" end
    if frame:find("/autograd/", 1, true) or frame:find("/ops/gradients.lua", 1, true) then return "autograd" end
    if frame:find("/core/", 1, true) or frame:find("/ops/", 1, true) then return "tensor and op planning" end
    return "other"
end

local function lua_profile()
    local profile = require("jit.profile")
    local states, samples_by_phase, frames = {}, {}, {}
    for _, name in ipairs(phases) do samples_by_phase[name] = {} end
    local phase
    profile.start("fi1", function(thread, samples, state)
        states[state] = (states[state] or 0) + samples
        if phase then
            local stack = profile.dumpstack(thread, "pF;", 2)
            local category = stack_category(state, stack:match("^[^;]+") or "")
            local counts = samples_by_phase[phase]
            counts[category] = (counts[category] or 0) + samples
            if phase == "backward" then
                local key = state .. "\t" .. stack
                frames[key] = (frames[key] or 0) + samples
            end
        end
    end)
    local loss = updates(2048, function(name) phase = name end)
    sync()
    profile.stop()
    for state in ("NICGJ"):gmatch(".") do
        print(("vm\t%s\t%s\t%d"):format(policy, state, states[state] or 0))
    end
    for _, name in ipairs(phases) do
        local counts = samples_by_phase[name]
        local categories = {}
        for category in pairs(counts) do categories[#categories + 1] = category end
        table.sort(categories)
        for _, category in ipairs(categories) do
            print(("sample\t%s\t%s\t%s\t%d"):format(policy, name, category, counts[category]))
        end
    end
    local ordered = {}
    for stack in pairs(frames) do ordered[#ordered + 1] = stack end
    table.sort(ordered, function(a, b) return frames[a] > frames[b] end)
    for i = 1, math.min(16, #ordered) do
        local stack = ordered[i]
        print(("backward_stack\t%d\t%s"):format(frames[stack], stack))
    end
    print(("profile_loss\t%s\t%.9g"):format(policy, loss:get()))
end

local function trace()
    ffi.cdef[[
        int cudaProfilerStart(void);
        int cudaProfilerStop(void);
        void snowmoon_range_push(const char *name);
        void snowmoon_range_pop(void);
    ]]
    local nvtx = ffi.load(assert(path, "expected the NVTX helper library"))
    local backward = require("snowmoon.autograd.backward")
    local function mark_call(name, fn)
        local function finish(...)
            nvtx.snowmoon_range_pop()
            return ...
        end
        return function(...)
            nvtx.snowmoon_range_push(name)
            return finish(fn(...))
        end
    end
    local run, publish = backward.run, backward.publish
    backward.run = mark_call("sm.host.backward.rules", run)
    backward.publish = mark_call("sm.host.backward.publish", publish)
    local labels = {}
    for _, name in ipairs(phases) do labels[name] = "sm.host." .. name end
    local phase
    local function mark(name)
        if phase then nvtx.snowmoon_range_pop() end
        if name then nvtx.snowmoon_range_push(labels[name]) end
        phase = name
    end
    api.check(api.cudart.cudaProfilerStart(), "start DLRM trace")
    local loss = updates(trace_updates, mark)
    sync()
    api.check(api.cudart.cudaProfilerStop(), "stop DLRM trace")
    backward.run, backward.publish = run, publish
    print(("trace_loss\t%s\t%.9g"):format(policy, loss:get()))
    if trace_snapshot then snapshot(trace_snapshot, loss, warmup + trace_updates) end
end

if mode == "time" then
    time_updates()
elseif mode == "lua" then
    lua_profile()
elseif mode == "check" then
    local loss = updates(trace_updates)
    sync()
    snapshot(assert(path, "expected a snapshot path"), loss, warmup + trace_updates)
else
    trace()
end
