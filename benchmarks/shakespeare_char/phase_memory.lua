-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Load with LuaJIT -l before running the six-layer training example.
local allocator_module = "snowmoon.backend.cuda.allocator"
local allocator = require(allocator_module)
local phases = { "initial_validation", "warmed_training", "forward", "backward", "update",
    "validation_with_training_state" }
local windows, origins = {}, { "setup", "warmup" }
local live = { setup = 0, warmup = 0 }
for _, name in ipairs(phases) do
    windows[name] = { start = {}, allocated = {}, reserved = {}, by_origin = {} }
    origins[#origins + 1] = name
    live[name] = 0
end

local requested, allocated, reserved = 0, 0, 0
local phase = "setup"
local active, training
local function snapshot(point)
    point.requested, point.allocated, point.reserved = requested, allocated, reserved
end

local function sample(window)
    if not window.start.allocated then snapshot(window.start) end
    if not window.allocated.allocated or allocated > window.allocated.allocated then
        snapshot(window.allocated)
        for _, name in ipairs(origins) do window.by_origin[name] = live[name] end
        window.at = phase
    end
    if not window.reserved.reserved or reserved > window.reserved.reserved then snapshot(window.reserved) end
end

package.loaded[allocator_module] = function(api)
    return allocator(api, {
        allocate = function(_, capacity, wanted, current, held)
            requested, allocated, reserved = wanted, current, held
            live[phase] = live[phase] + capacity
            if active then sample(active) end
            if training then sample(windows.warmed_training) end
            return phase
        end,
        release = function(origin, bytes, capacity)
            requested, allocated = requested - bytes, allocated - capacity
            live[origin] = live[origin] - capacity
        end,
    })
end

local function enter(name)
    phase, active = name, windows[name]
    if active then sample(active) end
end

local function report(name)
    local window = windows[name]
    local function point(label, current)
        assert(current.requested <= current.allocated and current.allocated <= current.reserved)
        print(("Memory | %s | %s | requested %d | allocated %d | reserved %d | cached %d bytes")
            :format(name, label, current.requested, current.allocated, current.reserved,
                current.reserved - current.allocated))
    end
    point("start", window.start)
    point("at allocated peak", window.allocated)
    point("at reserved peak", window.reserved)
    local total = 0
    for _, origin in ipairs(origins) do
        local bytes = window.by_origin[origin]
        if bytes > 0 then print(("Origin | %s | %s | %d allocated bytes"):format(name, origin, bytes)) end
        total = total + bytes
    end
    assert(total == window.allocated.allocated, "live allocation origins do not reconcile")
    print(("Peak region | %s | %s"):format(name, window.at))
end

local training_module = "examples.tiny_gpt.shakespeare_char_training"
local create = require(training_module)
local runtime = require("snowmoon.backend.cuda.runtime")
local sm = require("snowmoon")
local profile_validation = os.getenv("SNOWMOON_CHAR_PROFILE_VALIDATION") == "1"

package.loaded[training_module] = function(data, config, device, batch, microbatch)
    assert(device == "cuda", "phase memory measurement requires CUDA")
    local run = create(data, config, device, batch, microbatch)
    local update, forward, backward, validation = run.update, run.train_microbatch, run.backward, run.validation
    function run:update(...)
        training = self.step >= 1
        enter(training and "update" or "warmup")
        if training then sample(windows.warmed_training) end
        local loss, norm, lr = update(self, ...)
        training = false
        return loss, norm, lr
    end
    function run.train_microbatch(...)
        if training then enter("forward") end
        local loss = forward(...)
        if training then enter("update") end
        return loss
    end
    function run.backward(...)
        if training then enter("backward") end
        backward(...)
    end
    function run:validation(...)
        local name = self.step == 0 and "initial_validation" or "validation_with_training_state"
        local api = profile_validation and self.step > 0 and runtime.load()
        if api then api.check(api.cudart.cudaProfilerStart(), "start validation profile") end
        enter(name)
        local loss = validation(self, ...)
        if api then api.check(api.cudart.cudaProfilerStop(), "stop validation profile") end
        assert(sm.memory.stats().pressure_retries == 0, "allocator pressure invalidated the phase snapshots")
        report(name)
        if self.step > 1 then
            for _, stage in ipairs({ "warmed_training", "forward", "backward", "update" }) do report(stage) end
        end
        return loss
    end
    return run
end
