-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local attention = sm.nn.scaled_dot_product_attention

local function random(shape, seed, dtype)
    local value = sm.rand(shape, sm.random.key(seed), { device = device })
    return dtype == "bfloat16" and value:cast(dtype) or value
end

local function close(a, b, tolerance)
    local error = (a - b):abs():max():get()
    assert(error <= (tolerance or 3e-6), "cached attention differs from the full sequence: " .. error)
end

local function parity(dtype)
    local q = random({ 2, 4, 7, 4 }, 23, dtype)
    local k = random({ 2, 7, 2, 4 }, 24, dtype):transpose(2, 3)
    local v = random({ 2, 2, 7, 3 }, 25, dtype)
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 9, key_depth = 4, value_depth = 3,
        dtype = dtype, device = device })
    local rotary = { base = 1000 }
    local expected = attention(sm.nn.rope(q, rotary), sm.nn.rope(k, rotary), v, { causal = true })
    local function append(last)
        local offset = cache:length()
        local positions = { base = 1000, position_offset = offset }
        return attention(sm.nn.rope(q:slice(3, offset + 1, last), positions),
            sm.nn.rope(k:slice(3, offset + 1, last), positions), v:slice(3, offset + 1, last), { cache = cache })
    end
    local tolerance = dtype == "bfloat16" and 4e-5 or nil
    local first, next, last = append(3), append(4), append(7)
    assert(cache:length() == 7 and cache:capacity() == 9)
    close(sm.concat({ first, next, last }, 3), expected, tolerance)

    -- Reuse a prompt, then reset and replace it with different data on the same storage.
    assert(cache:truncate(3) == cache)
    close(append(7), expected:slice(3, 4, 7), tolerance)
    assert(cache:reset() == cache and cache:length() == 0)
    local changed = random({ 2, 2, 1, 3 }, 26, dtype)
    local cq, ck = sm.nn.rope(q:slice(3, 1, 1), rotary), sm.nn.rope(k:slice(3, 1, 1), rotary)
    local actual = attention(cq, ck, changed, { cache = cache })
    close(actual, attention(cq, ck, changed, { causal = true }), tolerance)
end

local function failures()
    local cache = sm.nn.KVCache({ batch = 1, heads = 1, capacity = 2, key_depth = 1, device = device })
    local q = sm.zeros({ 1, 1, 1, 1 }, { device = device })
    local value = sm.tensor({ 2, 4 }, { 1, 1, 2, 1 }, { device = device })
    local v1, v2 = value:slice(3, 1, 1), value:slice(3, 2, 2)
    local function append(options, kv)
        return attention(q, q, kv or v1, options or { cache = cache })
    end
    check.fails("requires sm.no_grad", append)
    check.fails("unavailable inside sm.jit", function() sm.jit(function(x) return append(nil, x) end)(v1) end)
    sm.no_grad(function()
        check.fails("automatic offset", function() append({ cache = cache, causal = true, query_offset = 0 }) end)
        check.fails("automatic offset", function() append({ cache = cache, causal = false }) end)
        check.fails("automatic offset", function() append({ cache = cache, dropout = 0.25, seed = 11 }) end)
        check.fails("must have the same length", function() append(nil, value) end)
        check.fails("must match cache device and dtype", function() append(nil, v1:cast("bfloat16")) end)
        check.fails("query and key chunk lengths must match", function() attention(q, value, value, { cache = cache }) end)
        assert(cache:length() == 0)
        check.tensor(append(), { 1, 1, 1, 1 }, { 2 }, 0)
        local wrong = sm.zeros({ 1, 3 }, { device = device })
        check.fails("attention_mask must broadcast", function()
            append({ cache = cache, attention_mask = wrong }, v2)
        end)
        assert(cache:length() == 1)
        local blocked = sm.tensor({ 1, 0 }, { 1, 2 }, { device = device })
        check.tensor(append({ cache = cache, attention_mask = blocked }, v2), { 1, 1, 1, 1 }, { 4 }, 0)
        check.fails("capacity exceeded", append)
        assert(cache:length() == 2)
        cache:truncate(1)
        check.tensor(append(nil, v2), { 1, 1, 1, 1 }, { 3 }, 0)
        check.fails("within the populated prefix", function() cache:truncate(3) end)
        local _, allocations = check.allocations(function() return cache:reset() end)
        assert(allocations == 0 and cache:length() == 0)
    end)
end

local function layer()
    local module = sm.nn.Attention(8, { heads = 2, context = 4, seed = 73, device = device })
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 8, key_depth = 4, device = device })
    local input = random({ 2, 4, 8 }, 45)
    local expected = module(input)
    local first = module(input:slice(2, 1, 2), { cache = cache })
    close(first, expected:slice(2, 1, 2))
    local projection = module.project.forward
    module.project.forward = function() error("projection failed") end
    check.fails("projection failed", function() module(input:slice(2, 3, 4), { cache = cache }) end)
    module.project.forward = projection
    assert(cache:length() == 2)
    local last = module(input:slice(2, 3, 4), { cache = cache })
    close(last, expected:slice(2, 3, 4))
    check.fails("exceeds Attention context", function() module(input:slice(2, 1, 1), { cache = cache }) end)
    assert(cache:length() == 4)
end

failures()
sm.no_grad(parity, "float32")
sm.no_grad(parity, "bfloat16")
sm.no_grad(layer)
print("PASS " .. device .. " KV cache prefill, incremental GQA and RoPE, masks, rollback, reset, and Attention integration")
