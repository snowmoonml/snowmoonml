-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local clock = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local path, device, variant, action, reference_path = unpack(arg)
assert(path and (device == "cpu" or device == "cuda") and variant
    and (action == "verify" or action == "measure"),
    "usage: last_logits.lua CHECKPOINT|synthetic cpu|cuda 135m|1.7b|3b verify|measure [REFERENCE.json]")
assert(path ~= "synthetic" or (variant == "135m" and action == "verify"), "use checkpoint weights for timing")
local context = action == "measure" and 4096 or 32
local checkpoint = path
if checkpoint == "synthetic" then checkpoint = nil end
local model = build(checkpoint, context, device, false, false, nil, variant):eval()
local sync = device == "cuda" and sm.cuda.synchronize or function() end

local function inputs(values, batch, length)
    return sm.indices(values, { batch, length }, { device = device })
end

local function next_tokens(logits)
    local _, positions = sm.topk(logits, 1, 2)
    return positions:to("cpu"):reshape({ logits:shape()[1] }):to_table()
end

local function compare(actual, expected, limit)
    local relative = (actual - expected):square():sum():sqrt():get()
        / math.max(expected:square():sum():sqrt():get(), 1e-12)
    assert(relative < limit, ("relative L2 %.8g exceeds %.8g"):format(relative, limit))
    local a, b = next_tokens(actual), next_tokens(expected)
    for i = 1, #a do assert(a[i] == b[i], "greedy token mismatch at batch row " .. i) end
    return relative, a
end

if action == "verify" then
    local full_cache, last_cache = model:new_cache(2), model:new_cache(2)
    local prompt = inputs({ 1, 200, 51, 9, 100, 73, 280, 39 }, 2, 4)
    local full = model:decode(prompt, full_cache)
    local selected = sm.concat({ full:slice(1, 4, 4), full:slice(1, 8, 8) }, 1)
    local last = model:decode_last(prompt, last_cache)
    local relative, tokens = compare(last, selected, 2e-5)
    local chunk_cache = model:new_cache(2)
    local chunk_error = compare(model:prefill(prompt, chunk_cache, 3), selected, 2e-5)
    for _, layer in ipairs(chunk_cache) do assert(layer:length() == 4) end
    local short_cache = model:new_cache(2, 3)
    local ok = pcall(model.prefill, model, prompt, short_cache, 2)
    assert(not ok, "prefill exceeding KV capacity unexpectedly succeeded")
    for _, layer in ipairs(short_cache) do assert(layer:length() == 0, "prefill did not roll back") end
    for position = 5, 8 do
        local step = inputs(tokens, 2, 1)
        last = model:decode_last(step, last_cache)
        local error
        error, tokens = compare(last, model:decode(step, full_cache), 2e-5)
        relative = math.max(relative, error)
        assert(last_cache[1]:length() == position and full_cache[1]:length() == position)
    end
    print(json.encode({ check = "last vs. all logits", batch = 2, decode_steps = 4, relative_l2 = relative, chunked_prefill_relative_l2 = chunk_error }))

    if reference_path then
        local file = assert(io.open(reference_path))
        local reference = json.decode(file:read("*a"))
        assert(file:close())
        for _, fixture in ipairs(reference) do
            local ids = {}
            for i, token in ipairs(fixture.tokens) do ids[i] = token + 1 end
            local result = model:decode_last(inputs(ids, 1, #ids), model:new_cache(1))
            local expected = sm.tensor(fixture.logits, { 1, #fixture.logits }, { device = device })
            local error = compare(result, expected, 5e-4)
            print(json.encode({ check = "LibTorch vs. last logits", tokens = #ids, relative_l2 = error }))
        end
    end
    return
end

local function measured(mode, prompt, cache, length, trial)
    for _, layer in ipairs(cache) do layer:reset() end
    collectgarbage("collect")
    collectgarbage("collect")
    sync()
    sm.memory.reset_peak(device)
    local before = sm.memory.stats(device)
    local started = clock()
    local logits
    if mode == "chunked" then
        logits = model:prefill(prompt, cache, 512)
    elseif mode == "last" then
        logits = model:decode_last(prompt, cache)
    else
        logits = model:decode(prompt, cache)
    end
    local rows = logits:shape()[1]
    local token = tonumber(next_tokens(logits:slice(1, rows, rows))[1]) - 1
    sync()
    local elapsed_ms = clock() - started
    local after = sm.memory.stats(device)
    return { mode = mode, context = length, trial = trial, first_token = token, milliseconds = elapsed_ms,
        peak_allocated_bytes = tonumber(after.peak_allocated_bytes),
        incremental_peak_bytes = tonumber(after.peak_allocated_bytes - before.allocated_bytes) }
end

for _, length in ipairs({ 512, 2048, 4096 }) do
    local values = {}
    for i = 1, length do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
    local prompt = inputs(values, 1, length)
    local cache = model:new_cache(1, length)
    local expected = model:decode_last(prompt, cache):to("cpu")
    for _, layer in ipairs(cache) do layer:reset() end
    local chunked = model:prefill(prompt, cache, 512):to("cpu")
    local relative = compare(chunked, expected, 5e-4)
    print(json.encode({ check = "chunked vs. one-shot prefill", context = length, relative_l2 = relative }))

    local modes = { "all", "last", "chunked" }
    local first_token
    for _, mode in ipairs(modes) do
        local row = measured(mode, prompt, cache, length, 0)
        first_token = first_token or row.first_token
        assert(row.first_token == first_token, "warmup first token differs")
    end
    for trial = 1, #modes do
        for shift = 0, #modes - 1 do
            local mode = modes[(trial + shift - 1) % #modes + 1]
            local row = measured(mode, prompt, cache, length, trial)
            assert(row.first_token == first_token, "prefill first token differs")
            print(json.encode(row))
            io.flush()
        end
    end
end
