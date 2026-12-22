-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")

local device = arg[1] or "cuda"
local steps = tonumber(arg[2] or "1000")
local warmup = tonumber(arg[3] or "200")
local collection = arg[4] or "scoped"
local replacements = tonumber(arg[5] or "50")
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
assert(steps and warmup and steps % 2 == 0 and warmup % 2 == 0 and warmup >= 2 and steps > warmup,
    "step and warmup counts must be positive even integers, with fewer warmup steps")
assert(collection == "scoped" or collection == "auto" or collection == "soak" or collection == "reload"
    or (collection == "trim" and device == "cuda"), "expected scoped, auto, soak, reload, or CUDA trim")
assert(replacements and replacements >= 1 and replacements % 1 == 0, "expected a positive replacement count")
io.stdout:setvbuf("line")

local vocabulary = 17
local shapes = { { 2, 4 }, { 3, 8 } }
local function batch(shape)
    local count = shape[1] * shape[2]
    local inputs, targets = {}, {}
    for i = 1, count do
        inputs[i] = (i - 1) % vocabulary + 1
        targets[i] = i % vocabulary + 1
    end
    return { input = sm.indices(inputs, shape, { device = device }),
        target = sm.indices(targets, { count }, { device = device }) }
end

local function train(model, optimizer, sample, graphs)
    -- Explicit collections restart LuaJIT's collector.
    if collection == "scoped" then collectgarbage("stop") end
    local target = sample.target
    local logits = model(sample.input):reshape({ target:numel(), vocabulary })
    local loss = sm.nn.cross_entropy(logits, target)
    if graphs then graphs[loss] = true end
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite Tiny GPT loss")
    loss:backward()
    optimizer:step()
    optimizer:zero_grad()
    if collection == "scoped" then
        assert(not collectgarbage("isrunning"), "collector restarted inside a measured step")
    end
    return value
end

local function train_replacement(batches, updates, tracked)
    local model = TinyGPT(vocabulary, 8, 16, 2, device)
    local parameters = model:parameters()
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.003 })
    tracked[model], tracked[optimizer] = "model", "optimizer"
    for _, parameter in ipairs(parameters) do tracked[parameter] = "parameter" end
    for step = 1, updates do
        train(model, optimizer, batches[(step - 1) % #batches + 1])
    end
end

local function trim_cache()
    local before = sm.memory.stats()
    sm.memory.empty_cache()
    local after = sm.memory.stats()
    assert(after.allocated_bytes == before.allocated_bytes and after.reserved_bytes == after.allocated_bytes,
        "trim failed to release only cached bytes")
    assert(after.cached_bytes == 0 and after.peak_allocated_bytes == before.peak_allocated_bytes
        and after.pressure_retries == before.pressure_retries, "trim changed allocation history")
    return before, after
end

local function replace_models()
    local batches = {}
    local tracked = setmetatable({}, { __mode = "k" })
    local baseline = 0
    for i, shape in ipairs(shapes) do
        local before = device == "cuda" and sm.memory.stats().allocated_bytes
        batches[i] = batch(shape)
        if device == "cuda" then
            baseline = sm.memory.stats().allocated_bytes
            local bytes = baseline - before
            -- Each batch keeps a float32 input tensor and a float32 target
            -- tensor in separate minimum-size (256-byte) allocator blocks.
            assert(bytes == 2 * 256, ("batch %d input and target should occupy 512 bytes, got %d"):format(i, bytes))
            print(("batch %dx%d | persistent input and target %d bytes"):format(shape[1], shape[2], bytes))
        end
    end
    local last_growth, high_water = 0, 0
    for cycle = 1, replacements do
        sm.memory.scope(train_replacement, batches, 24, tracked)
        local _, survivor = next(tracked)
        assert(not survivor, ("replacement %d retained a %s"):format(cycle, tostring(survivor)))
        if device == "cuda" then
            local stats = sm.memory.stats()
            assert(stats.allocated_bytes == baseline,
                ("replacement %d: expected %d live bytes, got %d"):format(cycle, baseline, stats.allocated_bytes))
            assert(stats.pressure_retries == 0, "CUDA pressure retry at replacement " .. cycle)
            if stats.reserved_bytes > high_water then
                last_growth, high_water = cycle, stats.reserved_bytes
            end
            local after
            if collection == "trim" then
                local _
                _, after = trim_cache()
            end
            if cycle == 1 or cycle == 10 or cycle == 25 or cycle % 50 == 0 or cycle == replacements then
                print(("replacement %d | live %d | reserved %d"):format(cycle, stats.allocated_bytes, stats.reserved_bytes))
                if after then print(("replacement %d | reserved after trim %d"):format(cycle, after.reserved_bytes)) end
            end
        end
    end
    if device == "cuda" and collection == "reload" then
        print(("last reservation increase at replacement %d | high water %d bytes"):format(last_growth, high_water))
    end
    print(("PASS %d model replacements with 24 training updates each"):format(replacements))
end

local function measure_trim()
    local ffi = require("ffi")
    ffi.cdef[[
        struct snowmoon_test_timespec { long sec, nsec; };
        int clock_gettime(int clock, struct snowmoon_test_timespec *time);
    ]]
    local clock = ffi.new("struct snowmoon_test_timespec[1]")
    local function milliseconds()
        assert(ffi.C.clock_gettime(1, clock) == 0, "could not read the Linux monotonic clock")
        return tonumber(clock[0].sec) * 1000 + tonumber(clock[0].nsec) / 1e6
    end
    local function timed_step(model, optimizer, sample)
        collectgarbage("stop")
        local start = milliseconds()
        train(model, optimizer, sample)
        local elapsed = milliseconds() - start
        assert(not collectgarbage("isrunning"), "automatic GC restarted inside a timed step")
        return elapsed
    end
    local model = TinyGPT(vocabulary, 8, 16, 2, "cuda")
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.003 })
    local sample = batch(shapes[2])
    for _ = 1, 25 do sm.memory.scope(timed_step, model, optimizer, sample) end
    local warm, first, second = {}, {}, {}
    for round = 1, 9 do
        warm[round] = sm.memory.scope(timed_step, model, optimizer, sample)
        local before, after = trim_cache()
        assert(before.reserved_bytes > after.reserved_bytes, "warm step left no usable cache")
        first[round] = sm.memory.scope(timed_step, model, optimizer, sample)
        local refill = sm.memory.stats()
        assert(refill.reserved_bytes > after.reserved_bytes and refill.cached_bytes > 0, "first step did not refill the cache")
        second[round] = sm.memory.scope(timed_step, model, optimizer, sample)
        local reused = sm.memory.stats()
        assert(reused.reserved_bytes == refill.reserved_bytes and reused.allocated_bytes == refill.allocated_bytes
            and reused.pressure_retries == refill.pressure_retries, "second step did not reuse the refilled pool")
        print(("timing %d | warm %.3f ms | first %.3f ms | second %.3f ms | refilled %d bytes")
            :format(round, warm[round], first[round], second[round], refill.reserved_bytes - after.reserved_bytes))
    end
    table.sort(warm)
    table.sort(first)
    table.sort(second)
    print(("median | warm %.3f ms | first %.3f ms | second %.3f ms"):format(warm[5], first[5], second[5]))
end

local function trim_workload()
    sm.memory.scope(replace_models)
    trim_cache()
    measure_trim()
end

local function log_stats(step, stats)
    print(("step %d | live %d | cached %d | reserved %d | peak live %d | retries %d")
        :format(step, stats.allocated_bytes, stats.cached_bytes, stats.reserved_bytes,
            stats.peak_allocated_bytes, stats.pressure_retries))
end

local function log_soak_blocks(blocks, previous, reserved_bytes)
    local sizes, accounted_bytes, fresh_bytes = {}, 0, 0
    for size, bin in pairs(blocks) do
        local reserved = bin.live_blocks + bin.cached_blocks
        assert(reserved == bin.fresh_allocations, "blocks unaccounted for in size class " .. size)
        assert(reserved == bin.peak_live_blocks, "new block with reusable capacity in size class " .. size)
        accounted_bytes = accounted_bytes + size * reserved
        sizes[#sizes + 1] = size
    end
    assert(accounted_bytes == reserved_bytes, "block sizes do not add up to reserved bytes")

    local deltas = {}
    table.sort(sizes)
    for _, size in ipairs(sizes) do
        local count = blocks[size].fresh_allocations - (previous[size] and previous[size].fresh_allocations or 0)
        if count > 0 then
            deltas[#deltas + 1] = ("%d:%d"):format(size, count)
            fresh_bytes = fresh_bytes + size * count
        end
    end
    print(("  new cudaMalloc blocks (bytes:count) %s | %d bytes")
        :format(#deltas > 0 and table.concat(deltas, " ") or "none", fresh_bytes))
end

local function soak()
    local model = TinyGPT(vocabulary, 8, 16, 2, device)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.003 })
    local batches = { batch(shapes[1]), batch(shapes[2]) }
    local cuda = device == "cuda" and require("snowmoon.backend.cuda.device")
    local initial, final, previous = {}, {}, {}
    local last_growth, high_water = 0, 0
    local warm_reserved
    assert(collectgarbage("isrunning"), "automatic collection must be active during the soak")
    for step = 1, steps do
        local index = (step - 1) % #batches + 1
        local loss = train(model, optimizer, batches[index])
        initial[index], final[index] = initial[index] or loss, loss
        if cuda then
            local stats = sm.memory.stats()
            if stats.reserved_bytes > high_water then
                last_growth, high_water = step, stats.reserved_bytes
            end
            assert(stats.pressure_retries == 0, "CUDA pressure retry at step " .. step)
            if step == warmup then warm_reserved = stats.reserved_bytes end
            if step == 1 or step % 500 == 0 or step == warmup or step == steps then
                local blocks = cuda.block_stats()
                log_stats(step, stats)
                log_soak_blocks(blocks, previous, stats.reserved_bytes)
                previous = blocks
            end
        end
    end
    for i, loss in ipairs(final) do assert(loss < initial[i], "soak workload did not learn batch " .. i) end
    print(("loss by batch | %.6f -> %.6f | %.6f -> %.6f"):format(initial[1], final[1], initial[2], final[2]))
    if cuda then
        local added = high_water - warm_reserved
        -- Late GC can raise a class peak by a few blocks. Bound the total drift over the final window.
        print(("last reservation increase at step %d | %d reserved bytes added after step %d (%.3f%%)")
            :format(last_growth, added, warmup, 100 * added / warm_reserved))
        assert(added <= warm_reserved / 100, "reserved CUDA bytes grew by more than 1% after warmup")
    end
end

local function probe_reuse(batches)
    local before = sm.memory.stats()
    for i, sample in ipairs(batches) do
        local cached_bytes = sm.memory.scope(function()
            local rows = sample.target:numel()
            local values = {}
            for index = 1, rows * vocabulary do values[index] = 0 end
            local probe = sm.tensor(values, { rows, vocabulary }, { device = "cuda" })
            local held = sm.memory.stats()
            assert(probe:numel() == #values and held.allocated_bytes > before.allocated_bytes,
                "probe should keep its storage alive")
            assert(held.reserved_bytes == before.reserved_bytes and held.cached_bytes < before.cached_bytes,
                "probe needed new pool storage for batch " .. i)
            return before.cached_bytes - held.cached_bytes
        end)
        local after = sm.memory.stats()
        assert(after.allocated_bytes == before.allocated_bytes and after.cached_bytes == before.cached_bytes,
            "probe storage did not return to the cache")
        print(("batch %d reused %d cached bytes for logits"):format(i, cached_bytes))
    end
end

local function exercise()
    local model = TinyGPT(vocabulary, 8, 16, 2, device)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.003 })
    local batches = { batch(shapes[1]), batch(shapes[2]) }
    local graphs = setmetatable({}, { __mode = "k" })
    local warm, first_growth
    local interval = math.min(warmup, 100)
    local initial, final = {}, {}
    for step = 1, steps do
        local index = (step - 1) % #batches + 1
        local value = sm.memory.scope(train, model, optimizer, batches[index], graphs)
        assert(next(graphs) == nil, "training retained an expired graph")
        initial[index], final[index] = initial[index] or value, value
        if device == "cuda" then
            local stats = sm.memory.stats()
            assert(stats.allocated_bytes + stats.cached_bytes == stats.reserved_bytes,
                "CUDA allocator accounting does not balance")
            if step == warmup then
                warm = stats
            elseif warm then
                assert(stats.allocated_bytes == warm.allocated_bytes, "live CUDA bytes changed at step " .. step)
                assert(stats.pressure_retries == warm.pressure_retries, "CUDA pressure retry at step " .. step)
                if stats.reserved_bytes > warm.reserved_bytes then first_growth = first_growth or step end
            end
            if step % interval == 0 or step == steps or step == warmup then
                log_stats(step, stats)
            end
        end
    end
    if device == "cuda" then
        probe_reuse(batches)
    end
    print(("loss by batch | %.6f -> %.6f | %.6f -> %.6f")
        :format(initial[1], final[1], initial[2], final[2]))
    return first_growth
end

local baseline = device == "cuda" and sm.memory.stats().allocated_bytes
if collection == "reload" or collection == "trim" then
    print(("Tiny GPT allocator | %s | %d model replacements | 24 updates per model | %s")
        :format(device, replacements, collection))
elseif collection == "soak" then
    print(("Tiny GPT allocator | %s | %d steps with automatic GC | final %d steps limited to 1%% cache growth")
        :format(device, steps, steps - warmup))
else
    print(("Tiny GPT allocator | %s | alternating 2x4 and 3x8 | %d warmup / %d total steps | GC %s")
        :format(device, warmup, steps, collection))
end
local start = os.time()
local workload = collection == "reload" and replace_models or collection == "soak" and soak or exercise
if collection == "trim" then workload = trim_workload end
local ok, growth = pcall(sm.memory.scope, workload)
if collection == "scoped" or collection == "trim" then collectgarbage("restart") end
assert(ok, growth)
if device == "cuda" then
    if collection == "trim" then trim_cache() end
    local after = sm.memory.stats()
    print(("after model scope | live %d | cached %d | reserved %d")
        :format(after.allocated_bytes, after.cached_bytes, after.reserved_bytes))
    assert(after.allocated_bytes == baseline, "live CUDA bytes remained after model teardown")
    if collection == "trim" then
        assert(after.reserved_bytes == baseline, "cached CUDA bytes remained after final trim")
    elseif collection == "soak" then
        local _, trimmed = trim_cache()
        assert(trimmed.reserved_bytes == baseline, "soak teardown left reserved CUDA bytes after trim")
        print(("after final trim | live %d | reserved %d"):format(trimmed.allocated_bytes, trimmed.reserved_bytes))
    end
end
assert(growth == nil, ("cache grew beyond the warmup boundary of %d steps, observed at step %s")
    :format(warmup, tostring(growth)))
print(("PASS %s Tiny GPT allocator workload | %ds elapsed"):format(device, os.time() - start))
