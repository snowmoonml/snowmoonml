-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local json = require("snowmoon.core.json")

local checkpoint, variant, length, count, mode = unpack(arg)
length, count = tonumber(length), tonumber(count)
assert(checkpoint and variant and length and count and length > 0 and count > 0
    and (mode == "separate" or mode == "packed"),
    "usage: trace_decode.lua CHECKPOINT VARIANT CONTEXT GENERATED separate|packed")
local model = build(checkpoint, length + count, "cuda", true, false, nil, variant, mode == "packed"):eval()
local values = {}
for i = 1, length do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
local prompt = sm.indices(values, { 1, length }, { device = "cuda" })
local fixed = os.getenv("SMOLLM_FIXED_DECODE") == "1"
local chunk = tonumber(os.getenv("SMOLLM_CHUNK") or "512")
assert(chunk and chunk >= 1 and chunk % 1 == 0, "invalid prefill chunk size")
local cache = model:new_cache(1, length + count, os.getenv("SMOLLM_KV_PREALLOCATE") == "1")
local exclude = sm.full({ 1, 1 }, -math.huge, { device = "cuda", dtype = "bfloat16" })

sm.no_grad(function()
    sm.matmul_precision("bfloat16", function()
        local logits = model:prefill(prompt, cache, chunk)
        for position = 1, count do
            local best = logits:argmax(2, true)
            local runner_up = sm.scatter(logits, 2, best, exclude):argmax(2, true)
            local indices = sm.concat({ best, runner_up }, 2)
            local scores = sm.gather(logits, 2, indices):to_table({ flat = true })
            local ids = indices:to_table({ flat = true })
            print(json.encode({ step = position, token = tonumber(ids[1]) - 1, runner_up = tonumber(ids[2]) - 1,
                logit = scores[1], runner_up_logit = scores[2], decode_input = fixed and "fixed-v1" or nil }))
            if position < count then
                local input = best
                if fixed then
                    local token = ((length + position) * 503) % model.architecture.vocabulary + 1
                    input = sm.indices({ token }, { 1, 1 }, { device = "cuda" })
                end
                logits = model:decode_last(input, cache)
            end
        end
    end)
end)
