-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local json = require("snowmoon.core.json")
local clock = require("benchmarks.clock")

local checkpoint, device, variant, precision, prompt, steps, depth, reps, chunk = unpack(arg)
prompt, steps, depth, reps, chunk = tonumber(prompt), tonumber(steps), tonumber(depth), tonumber(reps or "5"),
    tonumber(chunk or prompt or "256")
local function integer(value, min)
    return value and value < math.huge and value >= min and value % 1 == 0
end
assert(checkpoint and (device == "cpu" or device == "cuda") and variant
    and (precision == "fp32" or (device == "cuda" and precision == "bf16"))
    and integer(prompt, 1) and integer(steps, 1) and integer(depth, 0)
    and integer(reps, 2) and integer(chunk, 1),
    "usage: forward_bench.lua CHECKPOINT cpu|cuda VARIANT fp32|bf16 PROMPT STEPS DEPTH [REPS] [CHUNK]")

local narrow = precision == "bf16"
local capacity = math.max(depth, prompt) + steps
local model = build(checkpoint, capacity, device, narrow, false, nil, variant, narrow):eval()
local sync = device == "cuda" and sm.cuda.synchronize or function() end

local function input(count, offset)
    local ids = {}
    for i = 1, count do ids[i] = ((i + offset) * 503) % model.architecture.vocabulary + 1 end
    return sm.indices(ids, { 1, count }, { device = device })
end

local prompt_ids, prefix = input(prompt, 0), depth > 0 and input(depth, 0) or nil
local tokens = {}
for i = 1, steps do tokens[i] = input(1, math.max(prompt, depth) + i - 1) end

local function benchmark(name, prompt_count, decode_steps, prefix_count)
    local cache = model:new_cache(1, (prompt_count > 0 and prompt_count or prefix_count) + decode_steps, true)
    local function setup()
        local length = name == "decode" and prefix_count or 0
        for _, layer in ipairs(cache) do layer:truncate(length) end
        sync()
    end
    local function forward()
        local logits
        if prompt_count > 0 then
            logits = model:prefill(prompt_ids, cache, chunk)
            sync()
        end
        if decode_steps > 0 then
            -- llama-bench waits for each submitted decode step.
            for i = 1, decode_steps do
                logits = model:decode_last(tokens[i], cache)
                sync()
            end
        end
        return logits
    end

    -- Fill fixed-depth KV once. Dense cache truncation preserves these prefix rows.
    if prefix_count > 0 then model:prefill(prefix, cache, chunk) end
    setup()
    forward()

    local samples_ms, samples_tps, ordered = {}, {}, {}
    local expected
    for trial = 1, reps do
        setup()
        local start = clock()
        local logits = forward()
        local elapsed = clock() - start
        assert(elapsed > 0, "timer did not advance")
        samples_ms[trial] = elapsed
        samples_tps[trial] = (prompt_count + decode_steps) * 1000 / elapsed
        ordered[trial] = samples_tps[trial]

        local token = tonumber(logits:argmax(2, true):get(1, 1))
        expected = expected or token
        assert(token == expected, "repetition changed the final argmax")
        assert(cache[1]:length() == prefix_count + prompt_count + decode_steps, "unexpected KV length")
    end
    local total_tps = 0
    for _, value in ipairs(samples_tps) do total_tps = total_tps + value end
    local mean = total_tps / reps
    local sum_squared = 0
    for _, value in ipairs(samples_tps) do sum_squared = sum_squared + (value - mean)^2 end
    table.sort(ordered)
    print(json.encode({
        runtime = "Snowmoon", workload = name, device = device, variant = variant, precision = precision,
        n_prompt = prompt_count, n_gen = decode_steps, n_depth = prefix_count, chunk = chunk,
        cache = "preallocated_reused", samples_ms = samples_ms, samples_ts = samples_tps,
        avg_ts = mean, stddev_ts = math.sqrt(sum_squared / (reps - 1)),
        median_ts = (ordered[math.floor((reps + 1) / 2)] + ordered[math.ceil((reps + 1) / 2)]) / 2,
        final_argmax = expected - 1,
    }))
    io.flush()
end

local function run()
    benchmark("prompt", prompt, 0, 0)
    benchmark("decode", 0, steps, 0)
    if depth > 0 then benchmark("decode", 0, steps, depth) end
    benchmark("combined", prompt, steps, 0)
end

if narrow then sm.matmul_precision("bfloat16", run) else run() end
