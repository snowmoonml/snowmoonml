-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local llama = require("examples.llama.llama_model")
local fixture = require("tests.fixtures.long_context_lm")

local device = arg[1] or "cpu"
local tolerance = device == "cuda" and 3e-4 or 1e-4
local options = { device = device }

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end

local function close(actual, expected, limit, message)
    local error = (actual - expected):abs():max():get()
    assert(error <= (limit or tolerance), (message or "mismatch") .. ": " .. error)
end

local function load_fixture_model()
    local model = llama.new(llama.config_from_hf(fixture.config), device)
    local tensors = {}
    for name, info in pairs(fixture.weights) do
        tensors[name] = tensor(info.values, info.shape)
    end
    llama.load_hf_weights(model, tensors)
    return model
end

local function needle_vector()
    return { 1.5, -2.5, 3.5, -4.5 }
end

local function retrieval_probe(time, needle, scope)
    local depth = time
    local keys, values = {}, {}
    local needle_value = needle_vector()
    for row = 1, time do
        for column = 1, depth do
            keys[#keys + 1] = row == column and 1 or 0
        end
        if row == needle then
            for _, value in ipairs(needle_value) do values[#values + 1] = value end
        else
            local base = math.sin(row * 1.7)
            values[#values + 1] = base
            values[#values + 1] = math.cos(row * 0.9)
            values[#values + 1] = -base * 0.5
            values[#values + 1] = 0.25 * math.sin(row * 2.1)
        end
    end
    local query = {}
    for column = 1, depth do query[column] = column == needle and 1 or 0 end
    local q = tensor(query, { 1, 1, 1, depth })
    local k = tensor(keys, { 1, 1, time, depth })
    local v = tensor(values, { 1, 1, time, 4 })
    local config = { causal = true, query_offset = time - 1, scale = 24 }
    if scope then
        config.window_size = scope.window_size
        config.sink_tokens = scope.sink_tokens
    end
    return sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(q, k, v, config)
    end), v, needle_value
end

do
    local model = load_fixture_model()
    for _, case in ipairs(fixture.cases) do
        local ids = sm.indices(case.tokens, { 1, case.length }, { device = device, dtype = "int64" })
        local logits = sm.no_grad(function() return model(ids) end)
        local expected = tensor(case.logits, case.logits_shape)
        close(logits, expected, tolerance, "long-context fixture logits " .. case.name)
        local labels = sm.indices(case.labels, { 1, case.length }, { device = device, dtype = "int64" })
        local loss = sm.no_grad(function()
            return sm.nn.cross_entropy(logits:reshape({ case.length, fixture.config.vocab_size }),
                labels:reshape({ case.length })):get()
        end)
        assert(math.abs(loss - case.loss) <= tolerance, "long-context fixture loss " .. case.name)
    end

    local long = fixture.cases[2]
    local ids = sm.indices(long.tokens, { 1, long.length }, { device = device, dtype = "int64" })
    local full = sm.no_grad(function() return model(ids) end)
    local cache = sm.nn.KVCache({ batch = 1, heads = fixture.config.num_key_value_heads,
        key_depth = fixture.config.head_dim, value_depth = fixture.config.head_dim,
        capacity = long.length, device = device })
    local chunks = {}
    local cuts = { { 1, 16 }, { 17, 32 }, { 33, 48 }, { 49, 64 } }
    for _, cut in ipairs(cuts) do
        local first, last = cut[1], cut[2]
        chunks[#chunks + 1] = sm.no_grad(function()
            return model(ids:slice(2, first, last), { caches = { cache } })
        end)
    end
    assert(cache:length() == long.length, "long-context cache length mismatch")
    close(sm.concat(chunks, 2), full, tolerance, "long-context cached-prefix parity")
end

do
    for _, time in ipairs({ 64, 128, 256 }) do
        local needle = math.floor(time / 2) + 1
        local output, values, need = retrieval_probe(time, needle)
        local expected = tensor(need, { 1, 1, 1, 4 })
        close(output, expected, 2e-3, "long-context retrieval at " .. time)
        local other = values:clone()
        sm.no_grad(function()
            local row = needle == 1 and 2 or 1
            for feature = 1, 4 do
                other:set_(other:get(1, 1, row, feature) + 7, 1, 1, row, feature)
            end
        end)
        -- Rebuild the same query/key tensors and mutate non-needle values.
        local depth = time
        local q_values = {}
        for column = 1, depth do q_values[column] = column == needle and 1 or 0 end
        local keys = {}
        for row = 1, time do for column = 1, depth do keys[#keys + 1] = row == column and 1 or 0 end end
        local q = tensor(q_values, { 1, 1, 1, depth })
        local k = tensor(keys, { 1, 1, time, depth })
        local changed = sm.no_grad(function()
            return sm.nn.scaled_dot_product_attention(q, k, other,
                { causal = true, query_offset = time - 1, scale = 24 })
        end)
        close(changed, output, 2e-3, "retrieval excludes non-needle values")
        local touched = values:clone()
        sm.no_grad(function()
            for feature = 1, 4 do touched:set_(touched:get(1, 1, needle, feature) + 2, 1, 1, needle, feature) end
        end)
        local sensitive = sm.no_grad(function()
            return sm.nn.scaled_dot_product_attention(q, k, touched,
                { causal = true, query_offset = time - 1, scale = 24 })
        end)
        assert((sensitive - output):abs():max():get() > 0.1, "retrieval ignored needle value")
    end

    do
        local time = 128
        local sink_output, values, need = retrieval_probe(time, 1, { window_size = 16, sink_tokens = 1 })
        close(sink_output, tensor(need, { 1, 1, 1, 4 }), 2e-3, "retained sink retrieval")
        local hidden_output = retrieval_probe(time, 64, { window_size = 16, sink_tokens = 1 })
        assert((hidden_output - tensor(need, { 1, 1, 1, 4 })):abs():max():get() > 0.25,
            "out-of-window key was not blocked by scope")
        assert(values ~= nil)
    end
end

do
    for _, time in ipairs({ 64, 128 }) do
        local depth = time
        local q_values, k_values, values = {}, {}, {}
        for row = 1, time do
            for column = 1, depth do
                k_values[#k_values + 1] = row == column and 1 or 0
                local target = row == 1 and 1 or row - 1
                q_values[#q_values + 1] = column == target and 1 or 0
            end
            for feature = 1, 4 do
                values[#values + 1] = ((row * (feature + 2)) % 11 - 5) / 7
            end
        end
        local q = tensor(q_values, { 1, 1, time, depth })
        local k = tensor(k_values, { 1, 1, time, depth })
        local v = tensor(values, { 1, 1, time, 4 })
        local output = sm.no_grad(function()
            return sm.nn.scaled_dot_product_attention(q, k, v, { causal = true, scale = 24 })
        end)
        local expected = sm.no_grad(function()
            local parts = {}
            for row = 1, time do
                local source = row == 1 and 1 or row - 1
                parts[row] = v:slice(3, source, source)
            end
            return sm.concat(parts, 3)
        end)
        close(output, expected, 2e-3, "long-context copy probe at " .. time)
    end
end

do
    local time = 128
    local depth = time
    local q_values, k_values, values = {}, {}, {}
    for row = 1, time do
        for column = 1, depth do
            k_values[#k_values + 1] = row == column and 1 or 0
            q_values[#q_values + 1] = column == 1 and 1 or 0
        end
        for feature = 1, 4 do
            values[#values + 1] = row == 1 and feature * 1.25 or 1000 * (row + feature)
        end
    end
    local q = tensor(q_values, { 1, 1, time, depth })
    local k = tensor(k_values, { 1, 1, time, depth })
    local v = tensor(values, { 1, 1, time, 4 })
    local blocked = {}
    for column = 1, time do blocked[column] = (column > 1 and column < time) and 1 or 0 end
    local mask = tensor(blocked, { 1, time })
    local output = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(q:slice(3, time, time), k, v, {
            causal = true, query_offset = time - 1, scale = 24, attention_mask = mask,
        })
    end)
    check.tensor(output:to("cpu"), { 1, 1, 1, 4 }, { 1.25, 2.5, 3.75, 5 }, 2e-3)
    -- Poisoning the masked middle must not affect the filled boundary value.
    local changed = v:clone()
    sm.no_grad(function()
        for row = 2, time - 1 do
            for feature = 1, 4 do changed:set_(-5000, 1, 1, row, feature) end
        end
    end)
    local after = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(q:slice(3, time, time), k, changed, {
            causal = true, query_offset = time - 1, scale = 24, attention_mask = mask,
        })
    end)
    close(after, output, 2e-3, "fill-in-middle ignores masked hole values")
end

print("PASS " .. device .. " long-context retrieval, copy, fill-in-middle, cached-prefix parity, and independent Llama reference")
