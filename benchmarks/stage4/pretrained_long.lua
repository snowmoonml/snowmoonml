-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Real pretrained TinyStories-1M long-context check (>256-token local window):
-- full forward and cached chunked prefill parity against an independent
-- PyTorch/Transformers reference fixture.
-- Usage: luajit benchmarks/stage4/pretrained_long.lua [cpu|cuda] [model-dir] [long-reference-json]

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local now = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local model_dir = arg[2] or "build/pretrained/tinystories-1m"
local reference_path = arg[3] or "benchmarks/stage4/tinystories_long_reference.json"

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot open " .. path)
    local text = file:read("*a")
    file:close()
    return text
end

local function max_abs(left, right)
    assert(#left == #right, "logit sample sizes differ")
    local maximum = 0
    for index = 1, #left do
        local delta = math.abs(left[index] - right[index])
        if delta > maximum then maximum = delta end
    end
    return maximum
end

local reference = json.decode(read_file(reference_path))
assert(type(reference) == "table" and reference.sequence_length == 260
    and reference.window_size == 256, "unexpected long-context reference fixture")
local model = gpt_neo.from_pretrained(model_dir, { device = device, context = reference.sequence_length })
assert(model.config.context == 260 and model.config.window_size == 256)
local ids = sm.indices(reference.engine_ids, { 1, reference.sequence_length }, { device = device })

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end
synchronize()
local start = now()
local full = sm.no_grad(function() return model(ids) end)
synchronize()
local cold_ms = now() - start
synchronize()
start = now()
local warm_full = sm.no_grad(function() return model(ids) end)
synchronize()
local warm_ms = now() - start
assert((warm_full - full):abs():max():get() <= 1e-6, "repeated long-context forward changed logits")
assert(full:shape()[1] == 1 and full:shape()[2] == reference.sequence_length
    and full:shape()[3] == model.config.vocab_size, "unexpected long-context logits shape")
local tolerance = device == "cuda" and 1e-3 or 4e-4
local maximum_error = 0
for _, sample in ipairs(reference.positions) do
    local row = full:select(1, 1):select(1, sample.position + 1):to("cpu"):to_table({ flat = true })
    for index, column in ipairs(sample.top5_indices) do
        maximum_error = math.max(maximum_error, math.abs(row[column + 1] - sample.top5_values[index]))
    end
    for index, value in ipairs(sample.first8) do
        maximum_error = math.max(maximum_error, math.abs(row[index] - value))
    end
end

local caches = {}
local depth = model.config.hidden_size / model.config.num_heads
for layer = 1, model.config.num_layers do
    caches[layer] = sm.nn.KVCache({ batch = 1, heads = model.config.num_heads,
        capacity = reference.sequence_length, key_depth = depth, value_depth = depth, device = device })
end
local split = reference.prefill_split or 200
local first = sm.no_grad(function()
    return model(ids:slice(2, 1, split), { caches = caches })
end)
local second = sm.no_grad(function()
    return model(ids:slice(2, split + 1, reference.sequence_length), { caches = caches })
end)
local chunked = sm.concat({ first, second }, 2)
local cached_error = (chunked - full):abs():max():get()
local passed = maximum_error <= tolerance and cached_error <= tolerance
print(("STAGE4 pretrained_long_result passed=%s device=%s model=%s revision=%s length=%d window=%d splits=%d,%d prompt_max_error=%.9g cached_max_error=%.9g tolerance=%g cold_full_forward_ms=%.3f warm_full_forward_ms=%.3f")
    :format(tostring(passed), device, reference.model, reference.revision, reference.sequence_length,
        reference.window_size, split, reference.sequence_length - split, maximum_error, cached_error,
        tolerance, cold_ms, warm_ms))
assert(passed, "long-context TinyStories parity checks failed")
