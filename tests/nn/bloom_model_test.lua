-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local bloom = require("examples.bloom.bloom_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.bloom_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local function copy_table(source)
        local result = {}
        for key, value in pairs(source) do result[key] = value end
        return result
    end
    local config = bloom.config_from_hf(fixture.config)
    assert(config.model_type == "bloom" and config.tie_word_embeddings == true)
    assert(config.hidden_size == 6 and config.num_hidden_layers == 1 and config.num_attention_heads == 3)
    local model = bloom.new(config, device)
    local tensors = {}
    for name, entry in pairs(fixture.tensors) do tensors[name] = tensor(entry) end
    bloom.load_hf_weights(model, tensors)
    local ids = sm.indices(fixture.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
    local tolerance = device == "cuda" and 1e-9 or 1e-10
    local logits = sm.no_grad(function() return model(ids) end)
    check.tensor(logits, fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    local mask = sm.tensor(fixture.inputs.attention_mask, { 1, 4 }, { device = device, dtype = "float64" })
    local masked = sm.no_grad(function() return model(ids, { attention_mask = mask }) end)
    check.tensor(masked, fixture.expected.masked_logits.shape, fixture.expected.masked_logits.values, tolerance)

    local compiled = sm.jit(model)
    check.tensor(compiled(ids), fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    local imported = sm.jit_import(sm.jit_export(compiled))
    check.tensor(sm.no_grad(function() return imported(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local function new_caches()
        local caches = {}
        for layer = 1, config.num_hidden_layers do
            caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_attention_heads,
                key_depth = config.hidden_size / config.num_attention_heads,
                value_depth = config.hidden_size / config.num_attention_heads,
                capacity = config.context, device = device, dtype = config.dtype })
        end
        return caches
    end
    local caches = new_caches()
    local first_ids = sm.indices({ fixture.inputs.ids[1], fixture.inputs.ids[2] }, { 1, 2 },
        { device = device, dtype = "int64" })
    local second_ids = sm.indices({ fixture.inputs.ids[3], fixture.inputs.ids[4] }, { 1, 2 },
        { device = device, dtype = "int64" })
    local first = sm.no_grad(function() return model(first_ids, { caches = caches }) end)
    local second = sm.no_grad(function() return model(second_ids, { caches = caches }) end)
    check.tensor(sm.concat({ first, second }, 2),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local masked_caches = new_caches()
    local first_mask = sm.tensor({ 0, 1 }, { 1, 2 }, { device = device, dtype = "float64" })
    local masked_first = sm.no_grad(function()
        return model(first_ids, { caches = masked_caches, attention_mask = first_mask })
    end)
    local masked_second = sm.no_grad(function()
        return model(second_ids, { caches = masked_caches, attention_mask = mask })
    end)
    check.tensor(sm.concat({ masked_first, masked_second }, 2),
        fixture.expected.masked_logits.shape, fixture.expected.masked_logits.values, tolerance)

    local exported = bloom.hf_tensors(model)
    assert(exported["word_embeddings.weight"] ~= nil and exported["h.0.self_attention.dense.bias"] ~= nil)
    assert(exported["lm_head.weight"] == nil, "tied BLOOM export should omit the tied output tensor")
    local fresh = bloom.new(bloom.config_from_hf(fixture.config), device)
    bloom.load_hf_weights(fresh, exported)
    check.tensor(sm.no_grad(function() return fresh(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local prefixed = {}
    for name, value in pairs(exported) do prefixed["transformer." .. name] = value end
    local prefixed_model = bloom.new(bloom.config_from_hf(fixture.config), device)
    bloom.load_hf_weights(prefixed_model, prefixed)
    check.tensor(sm.no_grad(function() return prefixed_model(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local tied_tensors = copy_table(tensors)
    tied_tensors["lm_head.weight"] = tied_tensors["word_embeddings.weight"]
    bloom.load_hf_weights(fresh, tied_tensors)
    local mismatch = copy_table(tied_tensors)
    mismatch["lm_head.weight"] = tensor({ shape = { 5, 6 }, values = {
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8,
        1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0 } })
    check.fails("tied output weight does not match", function() bloom.load_hf_weights(fresh, mismatch) end)

    local untied_config = copy_table(fixture.config)
    untied_config.tie_word_embeddings = false
    local untied = bloom.new(bloom.config_from_hf(untied_config), device)
    local untied_tensors = copy_table(tensors)
    untied_tensors["lm_head.weight"] = tensor({
        shape = { 5, 6 }, values = {
            0.11, -0.21, 0.31, -0.41, 0.51, -0.61, 0.12, 0.22, -0.32, 0.42, -0.52, 0.62,
            -0.13, 0.23, 0.33, -0.43, 0.53, -0.63, 0.14, -0.24, 0.34, 0.44, -0.54, 0.64,
            0.15, 0.25, -0.35, 0.45, 0.55, -0.65,
        },
    })
    bloom.load_hf_weights(untied, untied_tensors)
    local untied_export = bloom.hf_tensors(untied)
    assert(untied_export["lm_head.weight"] ~= nil)
    local untied_fresh = bloom.new(bloom.config_from_hf(untied_config), device)
    bloom.load_hf_weights(untied_fresh, untied_export)
    local untied_logits = sm.no_grad(function() return untied(ids) end)
    check.tensor(sm.no_grad(function() return untied_fresh(ids) end),
        untied_logits:shape(), untied_logits:to_table({ flat = true }), tolerance)
    check.fails("missing HF BLOOM tensor: lm_head.weight", function()
        bloom.load_hf_weights(untied_fresh, tensors)
    end)

    local post_norm_config = copy_table(fixture.config)
    post_norm_config.apply_residual_connection_post_layernorm = true
    local post_model = bloom.new(bloom.config_from_hf(post_norm_config), device)
    bloom.load_hf_weights(post_model, tensors)
    local post_logits = post_model(ids)
    assert(post_logits:isfinite():all():get())
    local post_compiled = sm.jit(post_model)(ids)
    assert((post_logits - post_compiled):abs():max():get() <= tolerance)

    local dropout_config = copy_table(fixture.config)
    dropout_config.hidden_dropout = 0.25
    dropout_config.attention_dropout = 0.25
    local dropout_model = bloom.new(bloom.config_from_hf(dropout_config), device)
    bloom.load_hf_weights(dropout_model, tensors)
    dropout_model:eval()
    check.tensor(sm.no_grad(function() return dropout_model(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    dropout_model:train(true)
    local trained = sm.no_grad(function() return dropout_model(ids) end)
    assert(trained:isfinite():all():get())
    assert((trained - logits):abs():max():get() > 1e-6, "training dropout should affect BLOOM logits")

    local function modified(remove_key, add_key)
        local copy = {}
        for key, value in pairs(tensors) do
            if key ~= remove_key then copy[key] = value end
        end
        if add_key then copy[add_key] = tensor({ shape = { 1 }, values = { 0 } }) end
        return copy
    end
    check.fails("missing HF BLOOM tensor", function()
        bloom.load_hf_weights(bloom.new(config, device), modified("h.0.mlp.dense_h_to_4h.bias"))
    end)
    check.fails("unexpected HF BLOOM tensor", function()
        bloom.load_hf_weights(bloom.new(config, device), modified(nil, "h.0.extra"))
    end)
    check.fails("checkpoint shape mismatch", function()
        local bad = copy_table(tensors)
        bad["h.0.self_attention.dense.weight"] = tensor({ shape = { 2, 2 }, values = { 1, 2, 3, 4 } })
        bloom.load_hf_weights(bloom.new(config, device), bad)
    end)
    check.fails("attention_mask must have shape", function()
        model(ids, { attention_mask = sm.zeros({ 2, 4 }, { device = device, dtype = "float64" }) })
    end)
    check.fails("unknown BLOOM forward option", function()
        model(ids, { position_ids = ids })
    end)
    check.fails("input exceeds context", function()
        model(sm.indices({ 1, 2, 3, 4, 1, 2 }, { 1, 6 }, { device = device, dtype = "int64" }))
    end)
    local conflicting = copy_table(fixture.config)
    conflicting.n_head = 2
    check.fails("aliases disagree", function() bloom.config_from_hf(conflicting) end)
    check.fails("hidden_size must be divisible", function()
        local bad = copy_table(fixture.config)
        bad.n_embed = 5
        bloom.config_from_hf(bad)
    end)
    check.fails("pretraining_tp must be 1", function()
        local bad = copy_table(fixture.config)
        bad.pretraining_tp = 2
        bloom.config_from_hf(bad)
    end)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    bloom.save_pretrained(model, directory)
    local restored = bloom.from_pretrained(directory, { device = device })
    assert(restored.config.tie_word_embeddings == true and restored.config.context == fixture.config.context
        and restored.config.hidden_size == 6)
    check.tensor(sm.no_grad(function() return restored(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    check.fails("unknown BLOOM from_pretrained option", function()
        bloom.from_pretrained(directory, { extra = true })
    end)
    assert(os.execute("rm -rf '" .. directory .. "'"))
    print("PASS " .. device .. " BLOOM config, ALiBi/HF mapping, NumPy logits, masks, KV cache, compiled forward, and persistence")
end
