-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")

local path, fixture, device = arg[1], arg[2], arg[3] or "cpu"
assert(path and fixture and (device == "cpu" or device == "cuda"),
    "usage: verify_sampling.lua MODEL.safetensors TOKENS.txt [cpu|cuda]")

local file = assert(io.open(fixture, "r"))
local history = {}
for token in file:read("*a"):gmatch("%d+") do
    history[#history + 1] = tonumber(token) + 1
    if #history == 6 then break end
end
assert(file:close())
assert(#history == 6, "sampling probe requires a six-token prompt")

local steps, seed = 8, 1337
local model = build(path, #history + steps, device, false, false):eval()
local cache = model:new_cache(1)
local full_rng, cached_rng = sm.random.generator(seed), sm.random.generator(seed)
local options = { temperature = 0.8, top_k = 40, top_p = 0.9 }

local function ids(values) return sm.indices(values, { 1, #values }, { device = device }) end

local function next_token(logits, source)
    options.source = source
    return tonumber(sm.sample_token(logits:select(1, logits:shape()[1]), options):get())
end

local generated = sm.no_grad(function()
    local sequence = {}
    local logits = model:decode(ids(history), cache)
    for step = 1, steps do
        local expected = next_token(model(ids(history)), full_rng)
        local actual = next_token(logits, cached_rng)
        assert(expected == actual, ("seeded decoding differs at step %d: %d vs %d"):format(step, expected, actual))
        history[#history + 1], sequence[step] = actual, actual - 1
        if step < steps then logits = model:decode(ids({ actual }), cache) end
    end
    return sequence
end)
assert(full_rng:state_dict().block_low == steps and cached_rng:state_dict().block_low == steps)
print(("SmolLM2-135M %s | seed %d | all %d cached and full sampled token IDs match | %s")
    :format(device, seed, steps, table.concat(generated, " ")))
