-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local t5 = require("examples.t5.t5_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.t5_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local function copy_table(source)
        local result = {}
        for key, value in pairs(source) do result[key] = value end
        return result
    end

    local config = t5.config_from_hf(fixture.config)
    assert(config.model_type == "t5" and config.d_model == 8 and config.d_kv == 2)
    assert(config.gated and config.dense_act_fn == "gelu" and not config.tie_word_embeddings)
    local model = t5.new(config, device)
    local tensors = {}
    for name, entry in pairs(fixture.tensors) do tensors[name] = tensor(entry) end
    t5.load_hf_weights(model, tensors)

    local source = sm.indices(fixture.inputs.source_ids, { 1, 3 }, { device = device, dtype = "int64" })
    local decoder = sm.indices(fixture.inputs.decoder_ids, { 1, 3 }, { device = device, dtype = "int64" })
    local encoder_mask = sm.tensor(fixture.inputs.attention_mask, { 1, 3 }, { device = device, dtype = "float64" })
    local decoder_mask = sm.tensor(fixture.inputs.decoder_attention_mask, { 1, 3 },
        { device = device, dtype = "float64" })
    local tolerance = device == "cuda" and 1e-9 or 1e-10
    local logits = sm.no_grad(function()
        return model(source, {
            decoder_input_ids = decoder,
            attention_mask = encoder_mask,
            decoder_attention_mask = decoder_mask,
        })
    end)
    check.tensor(logits, fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local valid_encoder = sm.zeros({ 1, 3 }, { device = device, dtype = "float64" })
    local valid_decoder = sm.zeros({ 1, 4 }, { device = device, dtype = "float64" })
    local decoder2 = sm.indices(fixture.second.decoder_ids, { 1, 4 }, { device = device, dtype = "int64" })
    local second_logits = sm.no_grad(function()
        return model(source, {
            decoder_input_ids = decoder2,
            attention_mask = valid_encoder,
            decoder_attention_mask = valid_decoder,
        })
    end)
    check.tensor(second_logits, fixture.second.logits.shape, fixture.second.logits.values, tolerance)
    local compiled = sm.jit(model)
    local compiled_logits = compiled(source, decoder2)
    check.tensor(compiled_logits, fixture.second.logits.shape, fixture.second.logits.values, tolerance)
    local imported = sm.jit_import(sm.jit_export(compiled))
    check.tensor(sm.no_grad(function() return imported(source, decoder2) end),
        fixture.second.logits.shape, fixture.second.logits.values, tolerance)

    local caches = t5.new_caches(config)
    local first_ids = sm.indices({ 1, 2 }, { 1, 2 }, { device = device, dtype = "int64" })
    local second_ids = sm.indices({ 3, 4 }, { 1, 2 }, { device = device, dtype = "int64" })
    sm.no_grad(function()
        local first = model(source, {
            decoder_input_ids = first_ids, attention_mask = valid_encoder, decoder_caches = caches,
        })
        local second = model(source, {
            decoder_input_ids = second_ids, attention_mask = valid_encoder,
            decoder_attention_mask = sm.tensor({ 0, 0 }, { 1, 2 }, { device = device, dtype = "float64" }),
            decoder_caches = caches,
        })
        check.tensor(sm.concat({ first, second }, 2),
            fixture.second.logits.shape, fixture.second.logits.values, tolerance)
    end)

    local exported = t5.hf_tensors(model)
    assert(exported["encoder.block.0.layer.0.SelfAttention.q.weight"] ~= nil)
    assert(exported["decoder.block.0.layer.1.EncDecAttention.o.weight"] ~= nil)
    assert(exported["decoder.block.0.layer.2.DenseReluDense.wi_0.weight"] ~= nil)
    local fresh = t5.new(t5.config_from_hf(fixture.config), device)
    t5.load_hf_weights(fresh, exported)
    check.tensor(sm.no_grad(function()
        return fresh(source, { decoder_input_ids = decoder2, attention_mask = valid_encoder })
    end), fixture.second.logits.shape, fixture.second.logits.values, tolerance)

    local tied_config = copy_table(fixture.config)
    tied_config.tie_word_embeddings = true
    local tied = t5.new(t5.config_from_hf(tied_config), device)
    local tied_tensors = copy_table(tensors)
    tied_tensors["lm_head.weight"] = tied_tensors["shared.weight"]
    t5.load_hf_weights(tied, tied_tensors)
    local tied_exported = t5.hf_tensors(tied)
    assert(tied_exported["shared.weight"]:eq(tied_exported["lm_head.weight"]):all():get())
    local missing_head = copy_table(tied_tensors)
    missing_head["lm_head.weight"] = nil
    t5.load_hf_weights(tied, missing_head)
    local mismatch = copy_table(tied_tensors)
    mismatch["lm_head.weight"] = tensors["lm_head.weight"]
    check.fails("tied head does not match", function() t5.load_hf_weights(tied, mismatch) end)

    local relu_config = copy_table(fixture.config)
    relu_config.feed_forward_proj = "relu"
    relu_config.tie_word_embeddings = true
    local relu = t5.new(t5.config_from_hf(relu_config), device)
    local relu_exported = t5.hf_tensors(relu)
    assert(relu_exported["encoder.block.0.layer.1.DenseReluDense.wi.weight"] ~= nil
        and relu_exported["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"] == nil)
    local relu_logits = relu(source, { decoder_input_ids = decoder })
    assert(relu_logits:isfinite():all():get())
    t5.load_hf_weights(relu, relu_exported)

    local function modified(remove_key, add_key)
        local copy = {}
        for key, value in pairs(tensors) do
            if key ~= remove_key then copy[key] = value end
        end
        if add_key then copy[add_key] = tensor({ shape = { 1 }, values = { 0 } }) end
        return copy
    end
    check.fails("missing HF T5 tensor", function()
        t5.load_hf_weights(t5.new(config, device), modified("encoder.block.0.layer.1.layer_norm.weight"))
    end)
    check.fails("unexpected HF T5 tensor", function()
        t5.load_hf_weights(t5.new(config, device), modified(nil, "encoder.block.0.extra"))
    end)
    check.fails("checkpoint shape mismatch", function()
        local bad = copy_table(tensors)
        bad["encoder.block.0.layer.0.SelfAttention.q.weight"] =
            tensor({ shape = { 2, 2 }, values = { 1, 2, 3, 4 } })
        t5.load_hf_weights(t5.new(config, device), bad)
    end)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    t5.save_pretrained(model, directory)
    local restored = t5.from_pretrained(directory, { device = device })
    assert(restored.config.d_model == 8 and restored.config.feed_forward_proj == "gated-gelu"
        and restored.config.context == 6)
    check.tensor(sm.no_grad(function()
        return restored(source, {
            decoder_input_ids = decoder2, attention_mask = valid_encoder,
            decoder_attention_mask = valid_decoder,
        })
    end), fixture.second.logits.shape, fixture.second.logits.values, tolerance)
    check.fails("unknown T5 from_pretrained option", function()
        t5.from_pretrained(directory, { extra = true })
    end)
    assert(os.execute("rm -rf '" .. directory .. "'"))
    print("PASS " .. device .. " T5 config, HF mapping, NumPy logits, masks, KV cache, compiled forward, and persistence")
end
