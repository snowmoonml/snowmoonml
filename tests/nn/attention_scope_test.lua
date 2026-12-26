-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.attention_scope")

local device = arg[1] or "cpu"
local tolerance = device == "cuda" and 2e-4 or 2e-5

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end

local function close(actual, expected, limit, message)
    local error = (actual:cast("float32") - expected:cast("float32")):abs():max():get()
    assert(error <= (limit or tolerance), (message or "mismatch") .. ": " .. error)
end

local function blocked_mask(time, window, sinks)
    local values = {}
    for query = 1, time do
        for key = 1, time do
            local earliest = query - window + 1
            local allowed = key <= query and (key >= earliest or (sinks > 0 and key <= sinks))
            values[#values + 1] = allowed and 0 or 1
        end
    end
    return tensor(values, { 1, time, time })
end

local function deterministic_values(count, offset)
    local values = {}
    for index = 1, count do
        values[index] = (((index + offset) * 13) % 29 - 14) / 7
    end
    return values
end

for _, case in ipairs(fixture.cases) do
    local query = tensor(case.query, case.query_shape)
    local key = tensor(case.key, case.key_shape)
    local value = tensor(case.value, case.value_shape)
    local expected = tensor(case.expected, case.expected_shape)
    local options = { causal = true, window_size = case.window_size, sink_tokens = case.sink_tokens }
    if case.query_offset ~= nil then options.query_offset = case.query_offset end
    local actual = sm.nn.scaled_dot_product_attention(query, key, value, options)
    close(actual, expected, tolerance, "scope fixture " .. case.name)
end

do
    local batch, heads, kv_heads, time, depth = 2, 2, 1, 7, 3
    local q = tensor(deterministic_values(batch * heads * time * depth, 0),
        { batch, heads, time, depth })
    local k = tensor(deterministic_values(batch * kv_heads * time * depth, 3),
        { batch, kv_heads, time, depth })
    local v = tensor(deterministic_values(batch * kv_heads * time * 2, 6),
        { batch, kv_heads, time, 2 })
    local probe = tensor(deterministic_values(batch * heads * time * 2, 9),
        { batch, heads, time, 2 })
    local scope = { causal = true, window_size = 3, sink_tokens = 2 }
    local mapped = blocked_mask(time, 3, 2)
    local reference = { causal = true, attention_mask = mapped }
    close(sm.nn.scaled_dot_product_attention(q, k, v, scope),
        sm.nn.scaled_dot_product_attention(q, k, v, reference), tolerance, "GQA scope mask parity")
    check.gradient(function(value)
        return sm.nn.scaled_dot_product_attention(value, k, v, scope)
    end, { q })
    local scoped_grad = sm.grad(function(value)
        return (sm.nn.scaled_dot_product_attention(value, k, v, scope) * probe):sum()
    end)(q)
    local manual_grad = sm.grad(function(value)
        return (sm.nn.scaled_dot_product_attention(value, k, v, reference) * probe):sum()
    end)(q)
    close(scoped_grad, manual_grad, tolerance, "scope gradient parity")

    -- Sink retention and window exclusion are real visibility effects.
    local changed_v = deterministic_values(batch * kv_heads * time * 2, 6)
    local base = sm.nn.scaled_dot_product_attention(q, k, v, scope)
    local far = v:clone()
    sm.no_grad(function()
        for b = 1, batch do
            for column = 1, 2 do far:set_(far:get(b, 1, 3, column) + 1, b, 1, 3, column) end
            local src = far:get(b, 1, 3, 1)
            far:set_(src + 3, b, 1, 3, 2)
        end
    end)
    local sink_change = v:clone()
    sm.no_grad(function()
        for b = 1, batch do sink_change:set_(sink_change:get(b, 1, 1, 1) + 1, b, 1, 1, 1) end
    end)
    local scoped_far = sm.nn.scaled_dot_product_attention(q, k, far, scope)
    local scoped_sink = sm.nn.scaled_dot_product_attention(q, k, sink_change, scope)
    local causal_far = sm.nn.scaled_dot_product_attention(q, k, far, { causal = true })
    assert((base:slice(3, 7, 7) - scoped_far:slice(3, 7, 7)):abs():max():get() <= tolerance,
        "sliding window leaked an excluded key/value")
    assert((base:slice(3, 7, 7) - scoped_sink:slice(3, 7, 7)):abs():max():get() > 1e-4,
        "sink token did not remain visible outside the window")
    assert((sm.nn.scaled_dot_product_attention(q, k, v, { causal = true }):slice(3, 7, 7)
        - causal_far:slice(3, 7, 7)):abs():max():get() > 1e-4,
        "unscoped negative control did not observe excluded key/value")
    local combined_mask = tensor({
        0, 0, 0, 1, 1, 1, 1,
        0, 0, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1,
        1, 0, 0, 0, 1, 1, 1,
        1, 0, 0, 0, 0, 1, 1,
        1, 0, 0, 0, 0, 0, 1,
        1, 0, 1, 1, 1, 1, 0,
    }, { 1, 7, 7 })
    local combined_scope = { causal = true, window_size = 3, sink_tokens = 2, attention_mask = combined_mask }
    local combined_blocked = 1 - combined_mask:eq(0):cast("float32") * mapped:eq(0):cast("float32")
    local combined_manual = { causal = true, attention_mask = combined_blocked }
    close(sm.nn.scaled_dot_product_attention(q, k, v, combined_scope),
        sm.nn.scaled_dot_product_attention(q, k, v, combined_manual), tolerance,
        "window/sink intersects user attention_mask")
    local bias = tensor(deterministic_values(7 * 7 * heads, 11), { 1, heads, 7, 7 })
    local bias_scope = { causal = true, window_size = 3, sink_tokens = 2, bias = bias }
    local bias_manual = { causal = true, attention_mask = mapped, bias = bias }
    close(sm.nn.scaled_dot_product_attention(q, k, v, bias_scope),
        sm.nn.scaled_dot_product_attention(q, k, v, bias_manual), tolerance,
        "window/sink intersects additive bias")
end

do
    local time, depth, value_depth = 6, 2, 3
    local q = tensor(deterministic_values(time * depth, 1), { 1, 1, time, depth })
    local k = tensor(deterministic_values(time * depth, 4), { 1, 1, time, depth })
    local v = tensor(deterministic_values(time * value_depth, 7), { 1, 1, time, value_depth })
    local options = { causal = true, window_size = 3, sink_tokens = 1 }
    local full = sm.nn.scaled_dot_product_attention(q, k, v, options)
    sm.no_grad(function()
        local cache = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = depth,
            value_depth = value_depth, capacity = time, device = device })
        local first = sm.nn.scaled_dot_product_attention(q:slice(3, 1, 2), k:slice(3, 1, 2),
            v:slice(3, 1, 2), { causal = true, cache = cache, window_size = 3, sink_tokens = 1 })
        local second = sm.nn.scaled_dot_product_attention(q:slice(3, 3, 6), k:slice(3, 3, 6),
            v:slice(3, 3, 6), { causal = true, cache = cache, window_size = 3, sink_tokens = 1 })
        close(sm.concat({ first, second }, 3), full, tolerance, "SDPA cached window/sink parity")
        assert(cache:length() == time and cache:capacity() == time)
        -- Single-token decode over a retained full-prefix cache matches uncached scope.
        local decode_cache = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = depth,
            value_depth = value_depth, capacity = time, device = device })
        local prefix = sm.nn.scaled_dot_product_attention(q:slice(3, 1, 5), k:slice(3, 1, 5),
            v:slice(3, 1, 5), { causal = true, cache = decode_cache, window_size = 3, sink_tokens = 1 })
        local token = sm.nn.scaled_dot_product_attention(q:slice(3, 6, 6), k:slice(3, 6, 6),
            v:slice(3, 6, 6), { causal = true, cache = decode_cache, window_size = 3, sink_tokens = 1 })
        close(sm.concat({ prefix, token }, 3), full, tolerance, "SDPA single-token cached scope parity")
        assert(decode_cache:length() == time and decode_cache:capacity() == time)
        check.fails("window_size must be a positive exact integer", function()
            sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, window_size = 0 })
        end)
        check.fails("sink_tokens must be a non-negative exact integer", function()
            sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, window_size = 2, sink_tokens = -1 })
        end)
        check.fails("requires window_size", function()
            sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, sink_tokens = 1 })
        end)
        check.fails("requires causal=true", function()
            sm.nn.scaled_dot_product_attention(q, k, v, { window_size = 2 })
        end)
        check.fails("unknown scaled_dot_product_attention option", function()
            sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, window_size = 2, sliding = 1 })
        end)
    end)
end

do
    local time, width, heads = 7, 8, 2
    local layer = sm.nn.Attention(width, { heads = heads, context = 9, seed = 211,
        device = device, window_size = 3, sink_tokens = 2 })
    local base_layer = sm.nn.Attention(width, { heads = heads, context = 9, seed = 211, device = device })
    local input = tensor(deterministic_values(2 * time * width, 2), { 2, time, width })
    local masked = blocked_mask(time, 3, 2):reshape({ time, time })
    local expected = sm.no_grad(function()
        return base_layer(input, { attention_mask = masked })
    end)
    local actual = sm.no_grad(function() return layer(input) end)
    close(actual, expected, tolerance, "Attention scope equals manual mask")

    local probe = tensor(deterministic_values(2 * time * width, 5), { 2, time, width })
    local scoped_grad = sm.grad(function(value)
        return (layer(value) * probe):sum()
    end)(input)
    local manual_grad = sm.grad(function(value)
        return (base_layer(value, { attention_mask = masked }) * probe):sum()
    end)(input)
    close(scoped_grad, manual_grad, tolerance, "Attention scope gradient parity")
    check.gradient(function(x) return layer(x) end, { input })

    sm.no_grad(function()
        local cache = sm.nn.KVCache({ batch = 2, heads = heads, key_depth = width / heads,
            value_depth = width / heads, capacity = time, device = device })
        local chunks = {}
        local ranges = { { 1, 2 }, { 3, 4 }, { 5, 7 } }
        for _, range in ipairs(ranges) do
            local first, last = range[1], range[2]
            chunks[#chunks + 1] = layer(input:slice(2, first, last), { cache = cache })
        end
        assert(cache:length() == time)
        close(sm.concat(chunks, 2), actual, tolerance, "Attention cached scope parity")

        local padded = tensor(deterministic_values(2 * time * width, 3), { 2, time, width })
        local padding = tensor({ 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1 }, { 2, 7 })
        local full_masked = layer(padded, { padding_mask = padding })
        local reference = base_layer(padded, { padding_mask = padding, attention_mask = masked })
        close(full_masked, reference, tolerance, "Attention scope combines padding_mask")
        local cache2 = sm.nn.KVCache({ batch = 2, heads = heads, key_depth = width / heads,
            value_depth = width / heads, capacity = time, device = device })
        local parts = {}
        parts[1] = layer(padded:slice(2, 1, 3), { cache = cache2, padding_mask = padding:slice(2, 1, 3) })
        parts[2] = layer(padded:slice(2, 4, 7), { cache = cache2, padding_mask = padding })
        close(sm.concat(parts, 2), full_masked, tolerance, "Attention cached scope combines padding_mask")

        local user_mask = tensor({
            0, 1, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
        }, { 7, 7 })
        local combined = layer(input, { attention_mask = user_mask })
        local user_blocked = 1 - user_mask:eq(0):cast("float32") * masked:eq(0):cast("float32")
        local combined_ref = base_layer(input, { attention_mask = user_blocked })
        close(combined, combined_ref, tolerance, "Attention scope combines attention_mask")
    end)

    local compiled = sm.jit(layer)
    close(compiled(input), actual, tolerance, "JIT scope Attention parity")

    local bf_layer = sm.nn.Attention(width, { heads = heads, context = 9, seed = 211,
        device = device, window_size = 3, sink_tokens = 2 })
    local bf_input = input:cast("bfloat16")
    local bf_output = sm.no_grad(function() return bf_layer(bf_input) end)
    assert(bf_output:dtype() == "bfloat16" and bf_output:isfinite():all():get())
    local bf_reference = sm.no_grad(function() return layer(bf_input:cast("float32")) end)
    close(bf_output, bf_reference:cast("bfloat16"), 1e-3, "BF16 scope Attention parity")

    check.fails("window_size must be a positive exact integer", function()
        sm.nn.Attention(width, { heads = heads, context = 9, device = device, window_size = 0 })
    end)
    check.fails("sink_tokens must be a non-negative exact integer", function()
        sm.nn.Attention(width, { heads = heads, context = 9, device = device, window_size = 2, sink_tokens = 0.5 })
    end)
    check.fails("sink_tokens requires window_size", function()
        sm.nn.Attention(width, { heads = heads, context = 9, device = device, sink_tokens = 1 })
    end)
    check.fails("requires causal=true", function()
        sm.nn.Attention(width, { heads = heads, context = 9, device = device, causal = false, window_size = 2 })
    end)
    check.fails("tiled_attention does not support", function()
        sm.nn.Attention(64, { heads = 1, context = 4, device = "cpu", tiled_attention = true, window_size = 2 })
    end)
end

print("PASS " .. device .. " sliding-window and attention-sink scope, masks, cache, gradients, BF16, and JIT limits")
