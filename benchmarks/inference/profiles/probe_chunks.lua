-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local clock = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local checkpoint, variant, length = unpack(arg)
length = tonumber(length)
assert(checkpoint and variant and length and length >= 1024, "usage: probe_chunks.lua CHECKPOINT VARIANT CONTEXT [CHUNK ...]")
local chunks = {}
for i = 4, #arg do
    local chunk = tonumber(arg[i])
    assert(chunk and chunk >= 1 and chunk % 1 == 0, "chunk must be a positive integer")
    chunks[#chunks + 1] = chunk
end
if #chunks == 0 then chunks = { 512, 1024, 256 } end
local reverse = {}
for i = #chunks, 1, -1 do reverse[#reverse + 1] = chunks[i] end
local model = build(checkpoint, length, "cuda", true, false, nil, variant, true):eval()
local cache = model:new_cache(1, length, os.getenv("SMOLLM_KV_PREALLOCATE") == "1")
local probe_path = os.getenv("SMOLLM_PROBE")
local values = {}
for i = 1, length do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
local prompt = sm.indices(values, { 1, length }, { device = "cuda" })
local reference

local function collect()
    collectgarbage("collect")
    collectgarbage("collect")
    sm.cuda.synchronize()
end

local function run(chunk, trial)
    for _, layer in ipairs(cache) do layer:reset() end
    collect()
    sm.memory.reset_peak("cuda")
    local before = sm.memory.stats("cuda")
    local started = clock()
    local logits = model:prefill(prompt, cache, chunk)
    local token = logits:argmax(2, true):get(1, 1)
    local elapsed = clock() - started
    local peak = sm.memory.stats("cuda")
    local host = logits:cast("float32"):to("cpu")
    logits = nil
    reference = reference or host
    local drift = (host - reference):square():sum():sqrt():get() / reference:square():sum():sqrt():get()
    collect()
    local after = sm.memory.stats("cuda")
    return { variant = variant, context = length, chunk = chunk, trial = trial, first_token = tonumber(token) - 1,
        ttft_ms = elapsed, before_bytes = tonumber(before.allocated_bytes),
        peak_live_bytes = tonumber(peak.peak_allocated_bytes), peak_reserved_bytes = tonumber(peak.peak_reserved_bytes),
        after_gc_bytes = tonumber(after.allocated_bytes), relative_l2 = drift }
end

sm.no_grad(function()
    sm.matmul_precision("bfloat16", function()
        model:prefill(prompt:slice(2, 1, 1024), cache, 512):argmax(2, true):get(1, 1)
        for trial, order in ipairs({ chunks, reverse }) do
            for _, chunk in ipairs(order) do
                local ok, row = pcall(run, chunk, trial)
                print(json.encode(ok and row or { chunk = chunk, trial = trial, error = row }))
                io.flush()
            end
        end
    end)
end)

if reference and probe_path and probe_path ~= "" then
    local file = assert(io.open(probe_path, "w"))
    assert(file:write(json.encode(reference:to_table({ flat = true })), "\n"))
    assert(file:close())
end
