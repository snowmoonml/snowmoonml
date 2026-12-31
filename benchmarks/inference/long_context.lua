-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local clock = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local checkpoint, precision, only_length, reference_path, projection_mode = unpack(arg)
local lengths = { 8192, 16384, 32768 }
assert(checkpoint and (precision == "fp32" or precision == "bf16" or precision == "bf16-fast"),
    "usage: long_context.lua CHECKPOINT_INDEX fp32|bf16|bf16-fast [all|8192|16384|32768] [REFERENCE.json] [packed]")
assert(projection_mode == nil or projection_mode == "packed", "projection mode must be packed")
if only_length and only_length ~= "all" then
    only_length = tonumber(only_length)
    assert(only_length == 2048 or only_length == 4096 or only_length == 8192 or only_length == 16384
        or only_length == 24576 or only_length == 32768, "unsupported prompt length")
    lengths = { only_length }
end

local function setting(name, default, minimum)
    local raw = os.getenv(name)
    local value = raw and tonumber(raw) or (not raw and default)
    assert(value and value >= minimum and value % 1 == 0, "invalid " .. name)
    return value
end

local generated = setting("SMOLLM_GENERATED", 512, 2)
local soak_ms = setting("SMOLLM_SOAK_MS", 120000, 0)
local trials = setting("SMOLLM_TRIALS", 1, 1)
local chunk = setting("SMOLLM_CHUNK", 512, 1)
local preallocate = setting("SMOLLM_KV_PREALLOCATE", 0, 0)
local cold_cache = setting("SMOLLM_COLD_CACHE", 0, 0)
local sustained_ms = setting("SMOLLM_SUSTAINED_MS", 0, 0)
assert(preallocate <= 1 and cold_cache <= 1, "cache settings must be 0 or 1")
local variant = os.getenv("SMOLLM_VARIANT") or "3b"
local probe_path = os.getenv("SMOLLM_PROBE")
local trace_path = os.getenv("SMOLLM_TOKEN_TRACE")
local forced_decode = os.getenv("SMOLLM_FIXED_DECODE") == "1"
local load_start = clock()
local model = build(checkpoint, lengths[#lengths] + generated, "cuda", precision ~= "fp32", false, nil, variant,
    projection_mode == "packed"):eval()
if sustained_ms > 0 then
    sm.cuda.synchronize()
    print(json.encode({ runtime = "Snowmoon", stage = "load", elapsed_ms = clock() - load_start,
        pool = sm.memory.stats("cuda") }))
    io.flush()
end
local function greedy(logits)
    return logits:argmax(2, true)
end

local function run_request(prompt, cache, output_length, tokens, inputs)
    for _, layer in ipairs(cache) do layer:reset() end
    if sustained_ms == 0 then
        collectgarbage("collect")
        collectgarbage("collect")
    end
    sm.cuda.synchronize()
    sm.memory.reset_peak("cuda")
    local start_pool = sustained_ms > 0 and sm.memory.stats("cuda") or nil

    local start = clock()
    local token = greedy(model:prefill(prompt, cache, chunk))
    local first_token = tonumber(token:get(1, 1)) - 1
    local first_at = clock()
    local prefill
    if sustained_ms > 0 then
        prefill = sm.memory.stats("cuda")
        sm.memory.reset_peak("cuda")
    end
    if tokens then tokens[1] = first_token end

    for i = 2, output_length do
        token = greedy(model:decode_last(inputs and inputs[i - 1] or token, cache))
        if tokens then tokens[i] = tonumber(token:get(1, 1)) - 1 end
    end
    local last_token = tonumber(token:get(1, 1)) - 1
    local finished = clock()
    local memory = sm.memory.stats("cuda")
    return {
        runtime = "Snowmoon", precision = precision, context = prompt:shape()[2], generated = output_length,
        projections = projection_mode or "separate",
        decode_input = forced_decode and "fixed-v1" or nil,
        variant = variant, prefill_chunk = chunk, kv_preallocate = preallocate, cold_cache = cold_cache,
        first_token = first_token, last_token = last_token, ttft_ms = first_at - start,
        decode_ms = finished - first_at, total_ms = finished - start,
        peak_allocated_bytes = math.max(memory.peak_allocated_bytes, prefill and prefill.peak_allocated_bytes or 0),
        peak_reserved_bytes = math.max(memory.peak_reserved_bytes, prefill and prefill.peak_reserved_bytes or 0),
        peak_requested_bytes = math.max(memory.peak_requested_bytes, prefill and prefill.peak_requested_bytes or 0),
        start_pool = start_pool, prefill_pool = prefill, decode_pool = prefill and memory or nil,
    }
end

local function run(prompt, cache, output_length, tokens, inputs)
    if precision == "bf16-fast" then
        return sm.matmul_precision("bfloat16", run_request, prompt, cache, output_length, tokens, inputs)
    end
    return run_request(prompt, cache, output_length, tokens, inputs)
end

local function report(row)
    print(json.encode(row))
    io.flush()
end

if probe_path then
    local values = {}
    for i = 1, 512 do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
    local prompt = sm.indices(values, { 1, #values }, { device = "cuda" })
    local cache = model:new_cache(1, #values)
    local function probe()
        return model:prefill(prompt, cache, 512):cast("float32"):to("cpu")
    end
    local logits = precision == "bf16-fast" and sm.matmul_precision("bfloat16", probe) or probe()
    local file = assert(io.open(probe_path, "w"))
    assert(file:write(json.encode(logits:to_table({ flat = true })), "\n"))
    assert(file:close())
end

if reference_path and reference_path ~= "-" then
    local file = assert(io.open(reference_path))
    local reference = json.decode(file:read("*a"))
    assert(file:close())
    for _, fixture in ipairs(reference) do
        local ids = {}
        for i, token in ipairs(fixture.tokens) do ids[i] = token + 1 end
        local prompt = sm.indices(ids, { 1, #ids }, { device = "cuda" })
        local cache = model:new_cache(1, #ids)
        local actual
        if precision == "bf16-fast" then
            actual = sm.matmul_precision("bfloat16", model.decode_last, model, prompt, cache)
        else
            actual = model:decode_last(prompt, cache)
        end
        actual = actual:cast("float32")
        local expected = sm.tensor(fixture.logits, { 1, #fixture.logits }, { device = "cuda" })
        local relative = (actual - expected):square():sum():sqrt():get() / expected:square():sum():sqrt():get()
        report({ check = "LibTorch FP32 logits", precision = precision, context = #ids, relative_l2 = relative,
            first_token = tonumber(greedy(actual):get(1, 1)) - 1,
            reference_token = tonumber(greedy(expected):get(1, 1)) - 1 })
        assert(relative < 0.05, "logits exceeded the reference error bound")
    end
end

for _, length in ipairs(lengths) do
    local values = {}
    for i = 1, length do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
    local prompt = sm.indices(values, { 1, length }, { device = "cuda" })
    local cache = model:new_cache(1, length + generated, preallocate == 1)
    local inputs
    if forced_decode then
        local ids = {}
        for i = 1, generated - 1 do ids[i] = ((length + i) * 503) % model.architecture.vocabulary + 1 end
        local sequence = sm.indices(ids, { 1, #ids }, { device = "cuda" })
        inputs = {}
        for i = 1, #ids do inputs[i] = sequence:slice(2, i, i) end
    end
    if length == lengths[1] then
        local warmup_cache = cold_cache == 1 and model:new_cache(1, 528) or cache
        run(prompt:slice(2, 1, 512), warmup_cache, 16, nil, generated >= 16 and inputs or nil)
    end
    local started, trial, measured = clock(), 0, 0
    report({ runtime = "Snowmoon", precision = precision, context = length, stage = "start" })
    repeat
        trial = trial + 1
        if cold_cache == 1 and trial > 1 then cache = model:new_cache(1, length + generated, preallocate == 1) end
        local result = run(prompt, cache, generated, nil, inputs)
        measured = measured + result.total_ms
        result.trial = trial
        report(result)
    until trial >= trials and measured >= math.max(sustained_ms, length == 32768 and soak_ms or 0)
    if trace_path and trace_path ~= "" then
        assert(#lengths == 1, "token trace requires a single context")
        local tokens = {}
        if cold_cache == 1 then cache = model:new_cache(1, length + generated, preallocate == 1) end
        run(prompt, cache, generated, tokens, inputs)
        local file = assert(io.open(trace_path, "w"))
        assert(file:write(json.encode(tokens), "\n"))
        assert(file:close())
    end
    if length == 32768 then
        report({ runtime = "Snowmoon", precision = precision, context = length, trials = trial,
            measured_ms = measured, soak_wall_ms = clock() - started })
    end
end
