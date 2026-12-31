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

local function parity(dtype, preallocate)
    local q = random({ 2, 4, 7, 4 }, 23, dtype)
    local k = random({ 2, 7, 2, 4 }, 24, dtype):transpose(2, 3)
    local v = random({ 2, 2, 7, 3 }, 25, dtype)
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 9, key_depth = 4, value_depth = 3,
        dtype = dtype, device = device, preallocate = preallocate })
    local rotary = { base = 1000 }
    local expected = attention(sm.nn.rope(q, rotary), sm.nn.rope(k, rotary), v, { causal = true })
    local function append(last)
        local offset = cache:length()
        local positions = { base = 1000, position_offset = offset }
        return attention(sm.nn.rope(q:slice(3, offset + 1, last), positions),
            sm.nn.rope(k:slice(3, offset + 1, last), positions), v:slice(3, offset + 1, last), { cache = cache })
    end
    local tolerance = dtype == "bfloat16" and 4e-5 or nil
    if preallocate then
        assert(cache:allocated_capacity() == 0)
        check.fails("append operation failed", function()
            require("snowmoon.nn.kv_cache").with_append(cache, k:slice(3, 1, 3), v:slice(3, 1, 3),
                function() error("append operation failed") end)
        end)
        assert(cache:length() == 0 and cache:allocated_capacity() == 0)
    end
    local first = append(3)
    if preallocate then assert(cache:allocated_capacity() == 9) end
    local next, last = append(4), append(7)
    assert(cache:length() == 7 and cache:capacity() == 9)
    if preallocate then assert(cache:allocated_capacity() == 9) end
    close(sm.concat({ first, next, last }, 3), expected, tolerance)

    -- Reuse a prompt, then reset and replace it with different data on the same storage.
    assert(cache:truncate(3) == cache)
    close(append(7), expected:slice(3, 4, 7), tolerance)
    assert(cache:reset() == cache and cache:length() == 0)
    if preallocate then assert(cache:allocated_capacity() == 9) end
    local changed = random({ 2, 2, 1, 3 }, 26, dtype)
    local cq, ck = sm.nn.rope(q:slice(3, 1, 1), rotary), sm.nn.rope(k:slice(3, 1, 1), rotary)
    local actual = attention(cq, ck, changed, { cache = cache })
    close(actual, attention(cq, ck, changed, { causal = true }), tolerance)
end

local function lazy_capacity()
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 64, key_depth = 3, value_depth = 2,
        device = device })
    assert(cache:capacity() == 64 and cache:allocated_capacity() == 0)
    local q = random({ 2, 2, 3, 3 }, 61)
    local k = random({ 2, 2, 3, 3 }, 62)
    local v = random({ 2, 2, 3, 2 }, 63)
    sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, cache = cache })
    assert(cache:length() == 3 and cache:allocated_capacity() == 3)
    local q2 = random({ 2, 2, 2, 3 }, 66)
    local k2 = random({ 2, 2, 2, 3 }, 64)
    local v2 = random({ 2, 2, 2, 2 }, 65)
    local cache_api = require("snowmoon.nn.kv_cache")
    local tensor = require("snowmoon.core.tensor")
    local allocate = tensor.empty
    tensor.empty = function(shape, ...)
        if (shape[3] or 0) > 3 and shape[4] == 2 then error("value allocation failed") end
        return allocate(shape, ...)
    end
    local ok, message = pcall(cache_api.with_append, cache, k2, v2, function() end)
    tensor.empty = allocate
    assert(not ok and tostring(message):find("value allocation failed", 1, true), tostring(message))
    assert(cache:length() == 3 and cache:allocated_capacity() == 3)
    check.fails("append operation failed", function()
        cache_api.with_append(cache, k2, v2, function() error("append operation failed") end)
    end)
    assert(cache:length() == 3 and cache:allocated_capacity() == 3)
    local actual = sm.nn.scaled_dot_product_attention(q2, k2, v2, { causal = true, cache = cache })
    assert(cache:length() == 5 and cache:allocated_capacity() >= 5 and cache:allocated_capacity() <= 64)
    local expected = sm.nn.scaled_dot_product_attention(sm.concat({ q, q2 }, 3),
        sm.concat({ k, k2 }, 3), sm.concat({ v, v2 }, 3), { causal = true })
    close(actual, expected:slice(3, 4, 5))
    assert(cache:truncate(2) == cache and cache:length() == 2)
    cache:reset()
    assert(cache:length() == 0 and cache:allocated_capacity() >= 5)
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

local function wide_grouped_cache(format)
    local prefix, suffix = 1029, 5
    local length = prefix + suffix
    local value_depth = format == "bfloat16" and 4 or 3
    local q = random({ 2, 6, length, 4 }, 92, format)
    local k = random({ 2, 2, length, 4 }, 93, format)
    local v = random({ 2, 2, length, value_depth }, 94, format)
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = length + 1,
        key_depth = 4, value_depth = value_depth, dtype = format, device = device })
    local cache_options = { cache = cache }
    local function append(first, last)
        local a, b, c = q:slice(3, first, last), k:slice(3, first, last), v:slice(3, first, last)
        if format == "bfloat16" then return sm.matmul_precision("bfloat16", attention, a, b, c, cache_options) end
        return attention(a, b, c, cache_options)
    end
    append(1, 513)
    append(514, prefix)
    local expected = attention(q:slice(3, prefix + 1, length), k, v,
        { causal = true, query_offset = prefix })
    close(append(prefix + 1, length), expected, format == "bfloat16" and 2e-3 or 1e-5)
    assert(cache:length() == length)
end

local function split_grouped_decode()
    local cache_api = require("snowmoon.nn.kv_cache")
    local length = 8193
    local query = random({ 2, 16, 1, 128 }, 125, "bfloat16")
    local key = random({ 2, 4, length, 128 }, 126, "bfloat16")
    local value = random({ 2, 4, length, 128 }, 127, "bfloat16")
    local cache = sm.nn.KVCache({ batch = 2, heads = 4, key_depth = 128,
        capacity = length + 1, device = device, dtype = "bfloat16" })
    cache_api.with_append(cache, key, value, function() end)
    cache:truncate(length - 1)
    local expected = attention(query:cast("float32"), key:cast("float32"), value:cast("float32"),
        { causal = true, query_offset = length - 1 })
    local actual = sm.matmul_precision("bfloat16", attention, query, key:slice(3, length, length),
        value:slice(3, length, length), { cache = cache })
    close(actual, expected, 2e-5)
    assert(cache:length() == length)
end

local function tiled_grouped_append(queries, prefix)
    local cache_api = require("snowmoon.nn.kv_cache")
    prefix = prefix or 528
    local length = prefix + queries
    local query = random({ 2, 16, queries, 128 }, 131, "bfloat16")
    local key = random({ 2, 4, length, 128 }, 132, "bfloat16")
    local value = random({ 2, 4, length, 128 }, 133, "bfloat16")
    local cache = sm.nn.KVCache({ batch = 2, heads = 4, key_depth = 128,
        capacity = length, device = device, dtype = "bfloat16" })
    cache_api.with_append(cache, key:slice(3, 1, prefix), value:slice(3, 1, prefix), function() end)
    local actual = sm.matmul_precision("bfloat16", attention, query, key:slice(3, prefix + 1, length),
        value:slice(3, prefix + 1, length), { cache = cache })
    if queries == 65 or queries == 512 then
        local cached = require("snowmoon.nn.scaled_dot_product_attention").cached
        cache:truncate(prefix)
        local direct = sm.matmul_precision("bfloat16", cached, query, key:slice(3, prefix + 1, length),
            value:slice(3, prefix + 1, length), cache, nil, true):transpose(2, 3)
        assert(direct:dtype() == "bfloat16", "eligible cached prefill must write BF16")
        local tensor = require("snowmoon.core.tensor")
        assert(require("snowmoon.core.layout").is_contiguous(tensor.state(direct)),
            "cached prefill output projection must have contiguous token rows")
        local ffi = require("ffi")
        local reference = actual:transpose(2, 3):cast("bfloat16"):to("cpu")
        local host = direct:to("cpu")
        local bytes = host:numel() * 2
        assert(ffi.string(tensor.state(host).buffer.data, bytes)
            == ffi.string(tensor.state(reference).buffer.data, bytes), "direct cached prefill changed BF16 output bits")
    end
    local reference_offset = prefix
    if queries > 2048 then
        -- Validate the final tile without allocating a dense reference for every query.
        local first = queries - 15
        query = query:slice(3, first, queries)
        actual = actual:slice(3, first, queries)
        reference_offset = prefix + first - 1
    end
    local expected = attention(query:cast("float32"), key:cast("float32"), value:cast("float32"),
        { causal = true, query_offset = reference_offset })
    local error = (actual - expected):square():sum():sqrt():get() / expected:square():sum():sqrt():get()
    assert(error < 0.005, "tiled cache output exceeded the relative error bound: " .. error)
    assert(cache:length() == length)
end

local function tiled_unaligned_cache()
    local tensor = require("snowmoon.core.tensor")
    local prefill = require("snowmoon.backend.cuda.cached_prefill")
    local queries, keys = 65, 593
    local q = random({ 1, 1, 4 * queries, 128 }, 137, "bfloat16")
    local k = random({ 1, 1, keys, 128 }, 138, "bfloat16")
    local v = random({ 1, 1, keys, 128 }, 139, "bfloat16")
    local function shifted(value)
        local backing = tensor.empty({ value:numel() + 2 }, "cuda", "bfloat16")
        local view = backing:slice(1, 3, value:numel() + 2):reshape(value:shape())
        assert(tensor.state(view).offset == 2)
        view:copy_(value)
        return view
    end
    local function run(key, value)
        local out = tensor.empty(q:shape(), "cuda", "float32")
        local plan = { queries = queries, offset = keys - queries, divisor = math.sqrt(128) }
        prefill.forward(tensor.state(out), plan, { tensor.state(q), tensor.state(key), tensor.state(value) })
        return out
    end
    assert(run(k, v):eq(run(shifted(k), shifted(v))):all():get())
end

local function reorder()
    local cache_api = require("snowmoon.nn.kv_cache")
    local indexed = require("snowmoon.ops.primitives.indexed")
    local tensor = require("snowmoon.core.tensor")
    local cache = sm.nn.KVCache({ batch = 2, heads = 1, capacity = 64, key_depth = 1, value_depth = 2,
        device = device })
    local bad_rows = sm.indices({ 2, 0 }, { 2 }, { dtype = "int64", device = device })
    check.fails("out of range", function() cache:reorder(bad_rows) end)
    assert(cache:reorder({ 2, 1 }) == cache and cache:length() == 0)
    local key = sm.tensor({ 1, 2, 3, 4 }, { 2, 1, 2, 1 }, { device = device })
    local value = sm.tensor({ 11, 12, 13, 14, 21, 22, 23, 24 }, { 2, 1, 2, 2 }, { device = device })
    cache_api.with_append(cache, key, value, function() end)
    local unchanged, allocations = check.allocations(function() return cache:reorder({ 1, 2 }) end)
    assert(unchanged == cache and allocations == 0 and cache:allocated_capacity() == 2)
    local invalid = sm.indices({ 2, 3 }, { 2 }, { dtype = "int32" })
    check.fails("out of range", function() cache:reorder(invalid) end)
    local function inspect(expected_key, expected_value)
        cache_api.with_append(cache, key:slice(3, 1, 1), value:slice(3, 1, 1), function(k, v, offset)
            assert(offset == 2)
            check.tensor(k:slice(3, 1, 2), { 2, 1, 2, 1 }, expected_key)
            check.tensor(v:slice(3, 1, 2), { 2, 1, 2, 2 }, expected_value)
        end)
        cache:truncate(2)
    end
    local gather, allocate = indexed.gather, tensor.empty
    if device == "cpu" then
        tensor.empty = function(shape, ...)
            if shape[4] == 2 then error("injected value reorder failure") end
            return allocate(shape, ...)
        end
    else
        indexed.gather = function(input, axis, indices)
            assert(input:shape()[3] == 2 and indices:shape()[3] == 2, "reorder touched unused cache slots")
            if input:shape()[4] == 2 then error("injected value reorder failure") end
            return gather(input, axis, indices)
        end
    end
    local ok, message = pcall(cache.reorder, cache, { 2, 1 })
    indexed.gather, tensor.empty = gather, allocate
    assert(not ok and tostring(message):find("injected value reorder failure", 1, true), tostring(message))
    inspect({ 1, 2, 3, 4 }, { 11, 12, 13, 14, 21, 22, 23, 24 })
    local duplicate = sm.indices({ 2, 1, 2, 1 }, { 2, 2 }, { dtype = "int32", device = device }):select(2, 1)
    assert(cache:reorder(duplicate) == cache)
    assert(cache:allocated_capacity() == 4)
    inspect({ 3, 4, 3, 4 }, { 21, 22, 23, 24, 21, 22, 23, 24 })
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
        local reorder_rows = sm.indices({ 2, 1 }, { 2 }, { device = device, dtype = "int64" })
        local function with_swapped_prefix(t)
            local prefix = sm.index_select(t:slice(3, 1, 6), 1, reorder_rows)
            return sm.concat({ prefix, t:slice(3, 7, 7) }, 3)
        end
        local reordered_full = attention(q:slice(3, 1, 7), with_swapped_prefix(k), with_swapped_prefix(v), options)
        close(output, reordered_full:slice(3, 7, 7), 1e-5)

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
sm.no_grad(lazy_capacity)
sm.no_grad(parity, "float32")
sm.no_grad(parity, "bfloat16")
sm.no_grad(parity, "bfloat16", true)
sm.no_grad(layer)
if device == "cuda" then
    sm.no_grad(wide_grouped_cache, "float32")
    if require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16() then
        sm.no_grad(wide_grouped_cache, "bfloat16")
        sm.no_grad(split_grouped_decode)
        local capability = require("snowmoon.backend.cuda.runtime").load().capability
        if capability == 89 or capability == 90 then
            sm.no_grad(tiled_grouped_append, 512)
            sm.no_grad(tiled_grouped_append, 65)
            sm.no_grad(tiled_grouped_append, 377)
            sm.no_grad(tiled_grouped_append, 512, 529)
        end
        if capability == 89 then
            sm.no_grad(tiled_grouped_append, 2048)
            sm.no_grad(tiled_grouped_append, 4096)
            sm.no_grad(tiled_unaligned_cache)
        end
    end
end
sm.no_grad(reorder)
compact()
print("PASS " .. device .. " KV cache prefill, incremental GQA and RoPE, masks, rollback, reset, live reorder, compact retention, and Attention integration")
