-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Long-context verification workload: independent NumPy tiny-Llama logits/loss
-- references at 16 and 64 tokens, cached-prefix parity at 64 tokens, and
-- context-scaling latency medians/noise on CPU or CUDA.
-- Usage: luajit benchmarks/stage4/long_context.lua [cpu|cuda]

local sm = require("snowmoon")
local now = require("benchmarks.clock")
local llama = require("examples.llama.llama_model")
local fixture = require("tests.fixtures.long_context_lm")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(values)
    local copy = {}
    for i, value in ipairs(values) do copy[i] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device, dtype = "float32" })
end

local model = llama.new(llama.config_from_hf(fixture.config), device)
local tensors = {}
for name, info in pairs(fixture.weights) do tensors[name] = tensor(info.values, info.shape) end
llama.load_hf_weights(model, tensors)

local reference_logits_error, reference_loss_error = 0, 0
for _, case in ipairs(fixture.cases) do
    local ids = sm.indices(case.tokens, { 1, case.length }, { device = device, dtype = "int64" })
    local logits = sm.no_grad(function() return model(ids) end)
    local expected = tensor(case.logits, case.logits_shape)
    reference_logits_error = math.max(reference_logits_error,
        (logits - expected):abs():max():get())
    local labels = sm.indices(case.labels, { 1, case.length }, { device = device, dtype = "int64" })
    local loss = sm.no_grad(function()
        return sm.nn.cross_entropy(logits:reshape({ case.length, fixture.config.vocab_size }),
            labels:reshape({ case.length })):get()
    end)
    reference_loss_error = math.max(reference_loss_error, math.abs(loss - case.loss))
end

local long = fixture.cases[2]
local ids = sm.indices(long.tokens, { 1, long.length }, { device = device, dtype = "int64" })
local full = sm.no_grad(function() return model(ids) end)
local cache = sm.nn.KVCache({ batch = 1, heads = fixture.config.num_key_value_heads,
    key_depth = fixture.config.head_dim, value_depth = fixture.config.head_dim,
    capacity = long.length, device = device })
local chunks = {}
for _, cut in ipairs({ { 1, 16 }, { 17, 32 }, { 33, 48 }, { 49, 64 } }) do
    local first, last = cut[1], cut[2]
    chunks[#chunks + 1] = sm.no_grad(function()
        return model(ids:slice(2, first, last), { caches = { cache } })
    end)
end
assert(cache:length() == long.length)
local cached_prefix_error = (sm.concat(chunks, 2) - full):abs():max():get()

local timings = {}
local noise = {}
local samples = 7
for _ = 1, 2 do sm.no_grad(function() return model(ids) end) end
synchronize()
for _, context in ipairs({ 16, 32, 64 }) do
    local input = ids:slice(2, 1, context)
    sm.no_grad(function() return model(input) end)
    synchronize()
    local values = {}
    for sample = 1, samples do
        synchronize()
        local start = now()
        local logits = sm.no_grad(function() return model(input) end)
        synchronize()
        values[sample] = now() - start
        assert(logits:isfinite():all():get(), "long-context logits are not finite")
    end
    table.sort(values)
    timings[context] = median(values)
    noise[context] = { values[1], values[#values] }
end

local tolerance = device == "cuda" and 3e-4 or 1e-4
local passed = reference_logits_error <= tolerance and reference_loss_error <= tolerance
    and cached_prefix_error <= tolerance
print(("STAGE4 long_context_result passed=%s device=%s reference_logits_error=%.9g reference_loss_error=%.9g cached_prefix_error=%.9g tolerance=%g")
    :format(tostring(passed), device, reference_logits_error, reference_loss_error, cached_prefix_error, tolerance))
print(("STAGE4 long_context_timing_median_ms context16=%.4f context32=%.4f context64=%.4f")
    :format(timings[16], timings[32], timings[64]))
print(("STAGE4 long_context_noise context16_min_ms=%.4f context16_max_ms=%.4f context32_min_ms=%.4f context32_max_ms=%.4f context64_min_ms=%.4f context64_max_ms=%.4f")
    :format(noise[16][1], noise[16][2], noise[32][1], noise[32][2], noise[64][1], noise[64][2]))
assert(passed, "long-context workload checks failed")
