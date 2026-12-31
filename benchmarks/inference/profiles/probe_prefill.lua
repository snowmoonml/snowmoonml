-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local inference = require("snowmoon.ops.composites.attention_inference")
local prefill = require("snowmoon.backend.cuda.cached_prefill")
local json = require("snowmoon.core.json")

local tile, compare_loads = tonumber(arg[1]), arg[2] == "matrix"
assert((tile == 64 or tile == 128) and (not arg[2] or compare_loads), "usage: probe_prefill.lua 64|128 [matrix]")
-- Keep the generic path as the control even on GPUs using a tiled prefill by default.
prefill.supported = function() return false end
local queries, width, groups, heads_per_group = 512, 128, 8, 4
local scale = math.sqrt(width)

local function input(shape, seed)
    return (sm.rand(shape, sm.random.key(seed), { device = "cuda" }) * 2 - 1):cast("bfloat16")
end

local function median(fn)
    for _ = 1, 2 do fn() end
    local start, stop = sm.cuda.Event({ timing = true }), sm.cuda.Event({ timing = true })
    local times = {}
    for i = 1, 5 do
        start:record()
        fn()
        stop:record():synchronize()
        times[i] = start:elapsed_time(stop)
    end
    start:close()
    stop:close()
    table.sort(times)
    return times[3]
end

sm.no_grad(function()
    for _, keys in ipairs({ 512, 2048, 8192, 16384, 32768 }) do
        local offset = keys - queries
        local q = input({ 1, groups, heads_per_group * queries, width }, 2)
        local k = input({ 1, groups, keys + 64, width }, 3):slice(3, 1, keys)
        local v = input({ 1, groups, keys + 64, width }, 5):slice(3, 1, keys)
        local shape = q:shape()
        local plan = { queries = queries, offset = offset, divisor = scale }
        local inputs = { tensor.state(q), tensor.state(k), tensor.state(v) }
        local function prefill_step(matrix_loads)
            local output = tensor.empty(shape, "cuda", "float32")
            prefill.forward(tensor.state(output), plan, inputs, tile, matrix_loads)
            return output
        end
        local function candidate() return prefill_step(compare_loads) end
        local function scalar() return prefill_step(false) end
        local function baseline()
            return inference.cached(q, k, v, scale, queries, offset)
        end
        local reference = inference.cached(q:cast("float32"), k:cast("float32"), v:cast("float32"),
            scale, queries, offset)
        local result = candidate()
        local difference = result - reference
        local relative = difference:square():sum():sqrt():get() / reference:square():sum():sqrt():get()
        assert(relative < 0.005, "cached prefill exceeds error bound")
        local row = { keys = keys, queries = queries, tile = tile, relative_l2 = relative,
            baseline_ms = sm.matmul_precision("bfloat16", median, baseline), candidate_ms = median(candidate) }
        if compare_loads then
            row.scalar_ms = median(scalar)
            row.scalar_max_abs = (result - scalar()):abs():max():get()
            assert(row.scalar_max_abs == 0, "matrix loads changed the attention output")
        end
        print(json.encode(row))
        io.flush()
    end
end)
