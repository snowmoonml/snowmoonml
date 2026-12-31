-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local json = require("snowmoon.core.json")

local checkpoint, variant, chunk_size = unpack(arg)
local context, chunk = 24576, tonumber(chunk_size or "2048")
assert(checkpoint and variant and chunk and chunk % 1 == 0 and chunk >= 1 and context % chunk == 0,
    "usage: profile_prefill.lua CHECKPOINT VARIANT [CHUNK_DIVIDING_24576]")
local model = build(checkpoint, context + 1, "cuda", true, false, nil, variant, true):eval()
local cache = model:new_cache(1, context + 1, os.getenv("SMOLLM_KV_PREALLOCATE") == "1")
local values = {}
for i = 1, context do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
local prompt = sm.indices(values, { 1, context }, { device = "cuda" })

local function report(stage, offset, fn, ...)
    sm.cuda.synchronize()
    local result, logits = sm.testing.profile_cuda(fn, ...)
    print(json.encode({ stage = stage, offset = offset, token = tonumber(logits:argmax(2, true):get(1, 1)) - 1,
        gpu_ms = result.total_gpu_ms, cpu_ms = result.total_cpu_ms, operations = result.operations }))
    io.flush()
    return logits
end

sm.matmul_precision("bfloat16", function()
    model:prefill(prompt:slice(2, 1, chunk), cache, chunk)
    for _, layer in ipairs(cache) do layer:reset() end
    local offset, logits = 0
    for _, target in ipairs({ 0, math.floor(context / (2 * chunk)) * chunk, context - chunk }) do
        if target > offset then model:prefill(prompt:slice(2, offset + 1, target), cache, chunk) end
        logits = report("prefill", target, model.decode_last, model, prompt:slice(2, target + 1, target + chunk), cache)
        offset = target + chunk
    end
    local token = logits:argmax(2, true)
    report("decode", context, model.decode_last, model, token, cache)
end)
