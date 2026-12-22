-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")

local path, fixture, device = arg[1], arg[2], arg[3] or "cpu"
assert(path and fixture and (device == "cpu" or device == "cuda"),
    "usage: verify_cache.lua MODEL.safetensors TOKENS.txt [cpu|cuda]")

local tokens = {}
local file = assert(io.open(fixture, "r"))
for token in file:read("*a"):gmatch("%d+") do tokens[#tokens + 1] = tonumber(token) + 1 end
assert(file:close())
assert(#tokens >= 8, "the cache probe requires at least eight tokens")

local model = build(path, #tokens + 4, device, false, false):eval()
local cache = model:new_cache(1)
local function verify(sequence)
    local time = #sequence
    local ids = sm.indices(sequence, { 1, time }, { device = device })
    local expected = model(ids)
    local first = model:decode(ids:slice(2, 1, 4), cache)
    local one = model:decode(ids:slice(2, 5, 5), cache)
    local chunks = { first, one }
    for start = 6, time, 3 do
        chunks[#chunks + 1] = model:decode(ids:slice(2, start, math.min(time, start + 2)), cache)
    end
    local actual = sm.concat(chunks, 1)
    local error = (actual - expected):abs():max():get()
    local _, actual_top = sm.topk(actual, 1, 2)
    local _, expected_top = sm.topk(expected, 1, 2)
    assert(error < 0.003, ("cached SmolLM2 logits differ by %.6g"):format(error))
    local actual_ids, expected_ids = actual_top:to("cpu"), expected_top:to("cpu")
    for position = 1, time do
        assert(actual_ids:get(position, 1) == expected_ids:get(position, 1), "cached SmolLM2 top tokens differ")
    end
    for _, layer in ipairs(cache) do assert(layer:length() == time) end
    return error
end

local first = sm.no_grad(verify, tokens)
for _, layer in ipairs(cache) do layer:reset() end
local reversed = {}
for i = 1, #tokens do reversed[i] = tokens[#tokens + 1 - i] end
local second = sm.no_grad(verify, reversed)
print(("SmolLM2-135M %s | %d tokens per prompt | cached vs full max logit error %.6g, %.6g | all top tokens match")
    :format(device, #tokens, first, second))
