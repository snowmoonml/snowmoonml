-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local clock = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local checkpoint, device, variant, precision, context_text, projection_mode = unpack(arg)
local context = tonumber(context_text)
local chunk = tonumber(os.getenv("SMOLLM_CHUNK") or "512")
assert(chunk and chunk >= 1 and chunk % 1 == 0, "invalid prefill chunk size")
assert(checkpoint and (device == "cpu" or device == "cuda")
    and (variant == "135m" or variant == "1.7b" or variant == "3b" or variant == "mistral7b")
    and (precision == "fp32" or (precision == "bf16-fast" and device == "cuda"))
    and context and context >= 1 and context <= 65536 and context % 1 == 0
    and (projection_mode == nil or projection_mode == "packed"),
    "usage: profile_decode.lua CHECKPOINT cpu|cuda 135m|1.7b|3b|mistral7b fp32|bf16-fast PROMPT_LENGTH [packed]")

local model = build(checkpoint, context + 1, device, precision == "bf16-fast", false, nil, variant,
    projection_mode == "packed"):eval()
local values = {}
for i = 1, context do values[i] = (i * 503) % model.architecture.vocabulary + 1 end
local prompt = sm.indices(values, { 1, context }, { device = device })
local fixed = os.getenv("SMOLLM_FIXED_DECODE") == "1"
local cache = model:new_cache(1, context + 1, os.getenv("SMOLLM_KV_PREALLOCATE") == "1")
local function with_precision(fn, ...)
    if precision == "bf16-fast" then return sm.matmul_precision("bfloat16", fn, ...) end
    return fn(...)
end
local sync = device == "cuda" and sm.cuda.synchronize or function() end
local token = with_precision(model.prefill, model, prompt, cache, chunk):argmax(2, true)
if fixed then
    token = sm.indices({ ((context + 1) * 503) % model.architecture.vocabulary + 1 }, { 1, 1 }, { device = device })
end
local function step()
    return model:decode_last(token, cache):argmax(2, true)
end
local function reset()
    for _, layer in ipairs(cache) do layer:truncate(context) end
end

-- Keep the input and KV prefix fixed so the operation mix stays comparable.
local measurements = {}
local expected
for trial = 1, 8 do
    reset()
    sync()
    local start = clock()
    local output = with_precision(step)
    local result = tonumber(output:get(1, 1))
    if trial > 1 then measurements[#measurements + 1] = clock() - start end
    expected = expected or result
    assert(result == expected, "decode token changed between trials")
end
table.sort(measurements)

reset()
sync()
local profile = device == "cuda" and sm.testing.profile_cuda or sm.testing.profile
local report, output = profile(with_precision, step)
assert(tonumber(output:get(1, 1)) == expected, "profiling changed the decode token")
print(json.encode({ device = device, variant = variant, precision = precision, context = context,
    projections = projection_mode or "separate", prefill_chunk = chunk,
    decode_input = fixed and "fixed-v1" or nil,
    token = expected - 1, median_ms = measurements[4], trials = #measurements,
    profile_cpu_ms = report.total_cpu_ms, profile_gpu_ms = report.total_gpu_ms,
    operations = report.operations }))
