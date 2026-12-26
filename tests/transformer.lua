-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local device = arg[1] or "cpu"

require("tests.nn.embedding_test")(device)
require("tests.nn.layer_norm_test")(device)
require("tests.nn.rms_norm_test")(device)
require("tests.nn.batch_norm_test")(device)
require("tests.nn.attention_test")(device)
require("tests.nn.gpt_neo_test")(device)
require("tests.nn.gpt2_test")(device)
require("tests.nn.scaled_dot_product_attention_test")(device)
require("tests.nn.rope_test")(device)
require("tests.ops.composites.softmax_test")(device)
require("tests.nn.dropout_test")(device)
require("tests.ops.composites.gelu_test")(device)
require("tests.ops.primitives.silu_test")(device)
require("tests.data.shakespeare")

local model = TinyGPT(3, 4, 8, 2, device)
local input = sm.indices({ 1, 2, 3, 1, 2, 3, 1, 2 }, { 2, 4 }, { device = device })
local expected = sm.indices({ 2, 3, 1, 2, 3, 1, 2, 3 }, nil, { device = device })
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.02 })
local function loss()
    return sm.nn.cross_entropy(model(input):reshape({ 8, 3 }), expected)
end
local initial = sm.no_grad(loss):get()
for _ = 1, 8 do
    optimizer:zero_grad()
    loss():backward()
    for _, parameter in ipairs(parameters) do
        assert(parameter.grad and parameter:device() == device, "model parameter is disconnected or on the wrong device")
    end
    optimizer:step()
end
assert(sm.no_grad(loss):get() < 0.5 * initial, "tiny GPT failed to learn its next-token fixture")

do
    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 4,
        key_depth = 4, value_depth = 4, device = device })
    local full = sm.no_grad(function() return model(input) end)
    local chunks = {}
    chunks[1] = sm.no_grad(function() return model(input:slice(2, 1, 2), { cache = cache }) end)
    chunks[2] = sm.no_grad(function() return model(input:slice(2, 3, 3), { cache = cache }) end)
    chunks[3] = sm.no_grad(function() return model(input:slice(2, 4, 4), { cache = cache }) end)
    assert(cache:length() == 4, "TinyGPT cache length mismatch")
    local cached = sm.concat(chunks, 2)
    assert((cached - full):abs():max():get() <= 1e-4, "TinyGPT cached logits differ from full forward")
    cache:reset()
    local reloaded = sm.no_grad(function() return model(input:slice(2, 1, 2), { cache = cache }) end)
    assert((reloaded - full:slice(2, 1, 2)):abs():max():get() <= 1e-4, "TinyGPT cache reset mismatch")
    local function check_fails(fn) local ok = pcall(fn); assert(not ok, "expected cache error") end
    check_fails(function() model(input:slice(2, 1, 3), { cache = cache }) end)
    check_fails(function() model(input, { cache = cache }) end)
    check_fails(function() model(input, { other = 1 }) end)
end

do
    local padded_ids = sm.indices({ 1, 2, 3, 3, 1, 2, 1, 1 }, { 2, 4 }, { device = device })
    local padded_mask = sm.tensor({ 0, 0, 0, 1, 0, 0, 1, 1 }, { 2, 4 }, { device = device })
    local tolerance = device == "cuda" and 1e-4 or 1e-5
    local masked_full = sm.no_grad(function() return model(padded_ids, { padding_mask = padded_mask }) end)
    local prefix_one = sm.no_grad(function()
        return model(padded_ids:slice(1, 1, 1):slice(2, 1, 3))
    end)
    local prefix_two = sm.no_grad(function()
        return model(padded_ids:slice(1, 2, 2):slice(2, 1, 2))
    end)
    assert((masked_full:select(1, 1):slice(1, 1, 3) - prefix_one:select(1, 1))
        :abs():max():get() <= tolerance, "TinyGPT padding leaked into row 1 valid prefix")
    assert((masked_full:select(1, 2):slice(1, 1, 2) - prefix_two:select(1, 1))
        :abs():max():get() <= tolerance, "TinyGPT padding leaked into row 2 valid prefix")

    local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 4,
        key_depth = 4, value_depth = 4, device = device })
    local chunks = {}
    chunks[1] = sm.no_grad(function()
        return model(padded_ids:slice(2, 1, 1), { cache = cache,
            padding_mask = padded_mask:slice(2, 1, 1) })
    end)
    chunks[2] = sm.no_grad(function()
        return model(padded_ids:slice(2, 2, 3), { cache = cache,
            padding_mask = padded_mask:slice(2, 1, 3) })
    end)
    chunks[3] = sm.no_grad(function()
        return model(padded_ids:slice(2, 4, 4), { cache = cache, padding_mask = padded_mask })
    end)
    local cached_masked = sm.concat(chunks, 2)
    assert((cached_masked - masked_full):abs():max():get() <= tolerance,
        "TinyGPT cached padded chunks differ from full masked forward")
    cache:reset()
    local function check_fails(fn) local ok = pcall(fn); assert(not ok, "expected cache or mask error") end
    sm.no_grad(function() model(padded_ids:slice(2, 1, 1), { cache = cache,
        padding_mask = padded_mask:slice(2, 1, 1) }) end)
    check_fails(function() model(padded_ids:slice(2, 2, 2), { cache = cache,
        padding_mask = padded_mask }) end)
end

print("PASS " .. device .. " Transformer layers, numerical gradients, causal masking, cached TinyGPT inference, padding masks, and training smoke test")
