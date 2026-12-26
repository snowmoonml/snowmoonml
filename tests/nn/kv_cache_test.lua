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

local function compact()
    sm.no_grad(function()
        local q = random({ 2, 2, 12, 3 }, 51)
        local k = random({ 2, 2, 12, 3 }, 52)
        local v = random({ 2, 2, 12, 2 }, 53)
        local options = { causal = true, window_size = 3, sink_tokens = 1 }
        local full = sm.nn.scaled_dot_product_attention(q, k, v, options)
        local cache = sm.nn.KVCache({ batch = 2, heads = 2, key_depth = 3, value_depth = 2,
            capacity = 12, window_size = 3, sink_tokens = 1, device = device })
        assert(cache:window_size() == 3 and cache:sink_tokens() == 1)
        assert(cache:capacity() == 12 and cache:retained_capacity() == 4)
        assert(cache:length() == 0 and cache:retained_length() == 0)
        local chunks = {}
        for _, cut in ipairs({ { 1, 5 }, { 6, 6 }, { 7, 9 }, { 10, 12 } }) do
            local first, last = cut[1], cut[2]
            chunks[#chunks + 1] = sm.nn.scaled_dot_product_attention(q:slice(3, first, last),
                k:slice(3, first, last), v:slice(3, first, last), {
                    causal = true, cache = cache, window_size = 3, sink_tokens = 1,
                })
            assert(cache:length() == last)
            assert(cache:retained_length() <= cache:retained_capacity())
        end
        assert(cache:length() == 12 and cache:retained_length() == 4)
        close(sm.concat(chunks, 3), full, 1e-5)

        local layer = sm.nn.Attention(6, { heads = 2, context = 12, seed = 73,
            device = device, window_size = 3, sink_tokens = 1 })
        local input = random({ 2, 12, 6 }, 54)
        local expected = layer(input)
        local attention_cache = sm.nn.KVCache({ batch = 2, heads = 2, key_depth = 3,
            value_depth = 3, capacity = 12, window_size = 3, sink_tokens = 1, device = device })
        local pieces = {}
        pieces[1] = layer(input:slice(2, 1, 4), { cache = attention_cache })
        pieces[2] = layer(input:slice(2, 5, 12), { cache = attention_cache })
        close(sm.concat(pieces, 2), expected, 1e-5)
        assert(attention_cache:length() == 12 and attention_cache:retained_length() <= 4)

        local truncate_cache = sm.nn.KVCache({ batch = 2, heads = 2, key_depth = 3,
            value_depth = 2, capacity = 12, window_size = 3, sink_tokens = 1, device = device })
        sm.nn.scaled_dot_product_attention(q:slice(3, 1, 12), k:slice(3, 1, 12),
            v:slice(3, 1, 12), { causal = true, cache = truncate_cache,
                window_size = 3, sink_tokens = 1 })
        check.fails("cannot truncate across evicted positions", function()
            truncate_cache:truncate(11)
        end)
        assert(truncate_cache:length() == 12 and truncate_cache:retained_length() == 4)
        assert(truncate_cache:truncate(1) == truncate_cache)
        assert(truncate_cache:length() == 1 and truncate_cache:retained_length() == 1)
        truncate_cache:reset()
        assert(truncate_cache:length() == 0 and truncate_cache:retained_length() == 0)
        truncate_cache:truncate(0)

        local reorder_cache = sm.nn.KVCache({ batch = 2, heads = 2, key_depth = 3,
            value_depth = 2, capacity = 12, window_size = 3, sink_tokens = 1, device = device })
        sm.nn.scaled_dot_product_attention(q:slice(3, 1, 6), k:slice(3, 1, 6), v:slice(3, 1,6),
            { causal = true, cache = reorder_cache, window_size = 3, sink_tokens = 1 })
        reorder_cache:reorder({ 2, 1 })
        assert(reorder_cache:length() == 6 and reorder_cache:retained_length() <= 4)
        local output = sm.nn.scaled_dot_product_attention(q:slice(3, 7, 7), k:slice(3, 7, 7),
            v:slice(3, 7, 7), { causal = true, cache = reorder_cache,
                window_size = 3, sink_tokens = 1 })
        assert(output:isfinite():all():get())

        check.fails("window_size must be a positive exact integer", function()
            sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 1, capacity = 4, window_size = 0 })
        end)
        check.fails("sink_tokens must be a non-negative exact integer", function()
            sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 1, capacity = 4,
                window_size = 2, sink_tokens = -1 })
        end)
        check.fails("sink_tokens requires window_size", function()
            sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 1, capacity = 4, sink_tokens = 1 })
        end)
        check.fails("compact KV cache requires attention window_size", function()
            local c = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 3, capacity = 4,
                window_size = 2, device = device })
            sm.nn.scaled_dot_product_attention(q:slice(1, 1, 1):slice(3, 1, 1),
                k:slice(1, 1, 1):slice(3, 1, 1), v:slice(1, 1, 1):slice(3, 1, 1), { cache = c })
        end)
        check.fails("attention window_size exceeds compact KV cache retention", function()
            local c = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 3, capacity = 4,
                window_size = 2, device = device })
            sm.nn.scaled_dot_product_attention(q:slice(1, 1, 1):slice(3, 1, 1),
                k:slice(1, 1, 1):slice(3, 1, 1), v:slice(1, 1, 1):slice(3, 1, 1),
                { cache = c, window_size = 3 })
        end)
        check.fails("attention sink_tokens exceeds compact KV cache retention", function()
            local c = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 3, capacity = 4,
                window_size = 2, sink_tokens = 1, device = device })
            sm.nn.scaled_dot_product_attention(q:slice(1, 1, 1):slice(3, 1, 1),
                k:slice(1, 1, 1):slice(3, 1, 1), v:slice(1, 1, 1):slice(3, 1, 1),
                { cache = c, window_size = 2, sink_tokens = 2 })
        end)
        local compact_attention = sm.nn.Attention(4, { heads = 2, context = 6, seed = 77,
            device = device, window_size = 2, sink_tokens = 0 })
        local compact_attention_cache = sm.nn.KVCache({ batch = 1, heads = 2, key_depth = 2,
            capacity = 6, window_size = 2, device = device })
        local x = random({ 1, 3, 4 }, 78)
        check.fails("does not support padding_mask", function()
            compact_attention(x, { cache = compact_attention_cache,
                padding_mask = sm.zeros({ 1, 3 }, { device = device }) })
        end)
        assert(compact_attention_cache:length() == 0)
    end)
end

failures()
sm.no_grad(parity, "float32")
sm.no_grad(parity, "bfloat16")
sm.no_grad(layer)
compact()
print("PASS " .. device .. " KV cache prefill, incremental GQA and RoPE, masks, rollback, reset, compact retention, and Attention integration")
