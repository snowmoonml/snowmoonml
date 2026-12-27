-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/pretrained_cache.lua [cpu|cuda] [model-dir] [long-reference-json]
local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local files = require("snowmoon.core.checkpoint_file")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local model_dir = arg[2] or "build/pretrained/tinystories-1m"
local reference_path = arg[3] or "benchmarks/stage4/tinystories_long_reference.json"
local reference = sm.json.decode(files.with_file(reference_path, "rb", function(file)
    return assert(file:read("*a"))
end))
local ids = reference.engine_ids
local capacity = 260
assert(#ids >= capacity and reference.window_size == 256, "unexpected TinyStories reference fixture")
local model = gpt_neo.from_pretrained(model_dir, { device = device, context = capacity })
local config = model.config
assert(config.window_size == reference.window_size, "TinyStories attention window changed")

local rows = { 2, 2, 1 }
local batch = #rows
local steps = 4
local tolerance = device == "cuda" and 1e-3 or 4e-4
local function tokens(values, length)
    return sm.indices(values, { batch, length }, { device = device, dtype = "int64" })
end
local function from_row(row, position)
    return ids[(position - 1 + (row - 1) * 19) % #ids + 1]
end
local function measure(run)
    if device == "cuda" then sm.cuda.synchronize() end
    local start = now()
    local output = run()
    if device == "cuda" then sm.cuda.synchronize() end
    return output, now() - start
end

local function new_caches()
    local caches = {}
    for layer = 1, config.num_layers do
        caches[layer] = sm.nn.KVCache({ batch = batch, heads = config.num_heads, capacity = capacity,
            key_depth = config.hidden_size / config.num_heads, device = device })
        assert(caches[layer]:length() == 0 and caches[layer]:allocated_capacity() == 0)
    end
    return caches
end

local function allocated(caches, length)
    local slots = caches[1]:allocated_capacity()
    for _, cache in ipairs(caches) do
        assert(cache:length() == length and cache:allocated_capacity() == slots,
            "TinyStories layer caches disagree on length or allocation")
    end
    return slots
end

sm.no_grad(function()
    for _, length in ipairs({ 16, 64, 256 }) do
        local prompt, branches, suffix = {}, {}, {}
        for step = 1, steps do suffix[step] = {} end
        for row, source in ipairs(rows) do
            for position = 1, length do
                prompt[#prompt + 1] = from_row(row, position)
                branches[#branches + 1] = from_row(source, position)
            end
            for step = 1, steps do
                local id = row + (step - 1) * batch
                suffix[step][row] = id
                branches[#branches + 1] = id
            end
        end
        local prompt_ids = tokens(prompt, length)
        local full_prefill = sm.memory.scope(function()
            local baseline_caches = new_caches()
            local output, elapsed = measure(function() return model(prompt_ids, { caches = baseline_caches }) end)
            assert(allocated(baseline_caches, length) == length)
            return { logits = output:slice(2, length, length):clone(), elements = output:numel(), elapsed = elapsed }
        end)
        local caches = new_caches()
        local projected, last_prefill_ms = measure(function()
            return model(prompt_ids, { caches = caches, last_logits_only = true })
        end)
        assert(projected:shape()[2] == 1 and projected:numel() == batch * config.vocab_size
            and full_prefill.elements == projected:numel() * length, "TinyStories prefill output shape changed")
        local prefill_error = (projected - full_prefill.logits):abs():max():get()
        assert(prefill_error <= tolerance, "last-logit TinyStories prefill differs from full prefill: " .. prefill_error)
        local prefill_slots = allocated(caches, length)
        local _, reorder_ms = measure(function()
            for _, cache in ipairs(caches) do cache:reorder(rows) end
        end)
        assert(allocated(caches, length) == prefill_slots, "TinyStories reorder changed the cache allocation")
        local input = {}
        for step, ids_at_step in ipairs(suffix) do input[step] = tokens(ids_at_step, 1) end
        local decoded, decode_ms = measure(function()
            local outputs = {}
            for step, ids_at_step in ipairs(input) do
                outputs[step] = model(ids_at_step, { caches = caches })
                allocated(caches, length + step)
            end
            return outputs
        end)
        local cached = sm.concat(decoded, 2)
        local full = model(tokens(branches, length + steps)):slice(2, length + 1, length + steps)
        local delta = (cached - full):abs():max():get()
        assert(delta <= tolerance, "reordered TinyStories logits differ from full forward: " .. delta)
        assert((full:select(1, 1) - full:select(1, 2)):abs():max():get() > tolerance,
            "duplicate prompt branches did not exercise distinct suffixes")
        local final_slots = allocated(caches, length + steps)
        assert(prefill_slots == length and final_slots <= capacity and final_slots >= length + steps,
            "TinyStories backing allocation differs from its populated prefix")
        print(("STAGE4 pretrained_cache_result passed=true device=%s model=%s revision=%s batch=%d "
            .. "prefix=%d capacity=%d window=%d max_error=%.9g tolerance=%g prefill_ms=%.3f reorder_ms=%.3f decode_ms=%.3f "
            .. "last_prefill_ms=%.3f prefill_max_error=%.9g full_logits=%d last_logits=%d prefill_slots=%d final_slots=%d decode_steps=%d")
            :format(device, reference.model, reference.revision, batch, length, capacity, config.window_size,
                delta, tolerance, full_prefill.elapsed, reorder_ms, decode_ms, last_prefill_ms, prefill_error,
                full_prefill.elements, projected:numel(), prefill_slots, final_slots, steps))
    end
end)
