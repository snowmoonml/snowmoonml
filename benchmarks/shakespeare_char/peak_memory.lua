-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local allocator_module = "snowmoon.backend.cuda.allocator"
local allocator = require(allocator_module)
local regions = {
    "setup", "validation", "forward other", "attention", "layer_norm", "feedforward_linear", "gelu",
    "backward", "gradient clipping and other update work", "AdamW",
}
local indices, live_requests, live_blocks, peak_requests, peak_blocks = {}, {}, {}, {}, {}
for i, label in ipairs(regions) do
    indices[label] = i
    live_requests[i], live_blocks[i], peak_requests[i], peak_blocks[i] = 0, 0, 0, 0
end
local owner = indices.setup
local update, slice, peak_update, peak_slice, peak_owner = 0, 0, 0, 0, 0
local peak_allocated, peak_requested, peak_reserved = 0, 0, 0

-- Use fixed counters so the observer does not keep tensor pointers alive or
-- allocate Lua objects while recording a peak.
package.loaded[allocator_module] = function(api)
    return allocator(api, {
        allocate = function(bytes, capacity, requested, allocated, reserved)
            live_requests[owner] = live_requests[owner] + bytes
            live_blocks[owner] = live_blocks[owner] + capacity
            if allocated > peak_allocated then
                peak_allocated, peak_requested, peak_reserved = allocated, requested, reserved
                peak_update, peak_slice, peak_owner = update, slice, owner
                for i = 1, #regions do
                    peak_requests[i], peak_blocks[i] = live_requests[i], live_blocks[i]
                end
            end
            return owner
        end,
        release = function(origin, bytes, capacity)
            live_requests[origin] = live_requests[origin] - bytes
            live_blocks[origin] = live_blocks[origin] - capacity
        end,
    })
end

local sm = require("snowmoon")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local data = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))
local steps, evaluations = 32, 8

local function restore(previous, ok, ...)
    owner = previous
    if not ok then error((...), 0) end
    return ...
end

local function in_region(region, fn, ...)
    local previous = owner
    owner = region
    return restore(previous, pcall(fn, ...))
end

local profile = {}
function profile.wrap(name, fn)
    local region = assert(indices[name], "unknown allocation region " .. name)
    return function(...) return in_region(region, fn, ...) end
end

local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337,
    matmul_precision = "bfloat16", profile = profile }
local run = training(data, config, "cuda", 64, 8)
local scope = run.microbatch_scope
run.microbatch_scope = function(fn, ...)
    if owner == indices.validation then return scope(fn, ...) end
    slice = slice + 1
    return in_region(indices["forward other"], scope, fn, ...)
end
for _, optimizer in ipairs(run.optimizers) do
    optimizer.step = profile.wrap("AdamW", optimizer.step)
end

local function validation(step)
    local loss = in_region(indices.validation, run.validation, run, evaluations)
    print(("Validation %d | loss %.8f"):format(step, loss))
end

io.stdout:setvbuf("line")
validation(0)
for step = 1, steps do
    update, slice = step, 0
    local loss, norm, lr = in_region(indices["gradient clipping and other update work"], run.update, run)
    print(("Step %d/%d | train %.8f | grad norm %.7f | lr %.8g"):format(step, steps, loss, norm, lr))
end
slice = 0
validation(steps)

local stats = sm.memory.stats()
local requested, allocated = 0, 0
for i = 1, #regions do
    requested, allocated = requested + peak_requests[i], allocated + peak_blocks[i]
end
assert(requested == peak_requested and allocated == peak_allocated and allocated == stats.peak_allocated_bytes,
    "allocation attribution does not reconcile with the allocator peak")
local mib = 1024 ^ 2
print(("Peak | update %d | microbatch %d | while allocating %s"):format(peak_update, peak_slice, regions[peak_owner]))
print(("Peak | requested %.2f MiB | rounding %.2f MiB | cached %.2f MiB | reserved %.2f MiB")
    :format(requested / mib, (allocated - requested) / mib, (peak_reserved - allocated) / mib, peak_reserved / mib))

local order = {}
for i = 1, #regions do order[i] = i end
table.sort(order, function(a, b) return peak_blocks[a] > peak_blocks[b] end)
for _, i in ipairs(order) do
    if peak_blocks[i] > 0 then
        print(("Origin | %s | requested %.2f MiB | allocated %.2f MiB")
            :format(regions[i], peak_requests[i] / mib, peak_blocks[i] / mib))
    end
end
print(("PASS allocation accounting | peak allocated %d bytes | peak reserved %d bytes")
    :format(stats.peak_allocated_bytes, stats.peak_reserved_bytes))
