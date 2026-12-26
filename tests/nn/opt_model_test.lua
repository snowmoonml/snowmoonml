-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local opt = require("examples.opt.opt_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.opt_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local config = opt.config_from_hf(fixture.config)
    assert(config.model_type == "opt" and config.word_embed_proj_dim == 4 and config.hidden_size == 8)
    local model = opt.new(config, device)
    local tensors = {}
    for name, entry in pairs(fixture.tensors) do tensors[name] = tensor(entry) end
    opt.load_hf_weights(model, tensors)
    local ids = sm.indices(fixture.inputs.ids, { 1, 4 }, { device = device })
    local tolerance = device == "cuda" and 1e-9 or 1e-10
    local logits = sm.no_grad(function() return model(ids) end)
    check.tensor(logits, fixture.expected.shape, fixture.expected.values, tolerance)
    local compiled = sm.jit(model)
    local compiled_logits = compiled(ids)
    check.tensor(compiled_logits, fixture.expected.shape, fixture.expected.values, tolerance)
    local imported = sm.jit_import(sm.jit_export(compiled))
    check.tensor(sm.no_grad(function() return imported(ids) end),
        fixture.expected.shape, fixture.expected.values, tolerance)
    local all_valid_mask = sm.zeros({ 1, 4 }, { device = device, dtype = "float64" })
    check.tensor(sm.no_grad(function() return model(ids, { attention_mask = all_valid_mask }) end),
        fixture.expected.shape, fixture.expected.values, tolerance)

    local caches = {}
    for layer = 1, config.num_hidden_layers do
        caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_attention_heads,
            key_depth = config.head_dim, value_depth = config.head_dim,
            capacity = config.context, device = device, dtype = config.dtype })
    end
    local first_ids = sm.indices({ fixture.inputs.ids[1], fixture.inputs.ids[2] }, { 1, 2 }, { device = device })
    local second_ids = sm.indices({ fixture.inputs.ids[3], fixture.inputs.ids[4] }, { 1, 2 }, { device = device })
    local first_logits = sm.no_grad(function() return model(first_ids, { caches = caches }) end)
    local second_logits = sm.no_grad(function() return model(second_ids, { caches = caches }) end)
    check.tensor(sm.concat({ first_logits, second_logits }, 2),
        fixture.expected.shape, fixture.expected.values, tolerance)
    local chunk_mask = sm.tensor({ true, false }, { 1, 2 }, { device = device, dtype = "bool" })
    local full_mask = sm.tensor({ 0, 0, 1, 0 }, { 1, 4 }, { device = device, dtype = "float64" })
    sm.no_grad(function()
        local expected = model(ids, { attention_mask = full_mask }):slice(2, 3, 4)
        for _, mask in ipairs({ chunk_mask, full_mask }) do
            for _, cache in ipairs(caches) do cache:reset() end
            model(first_ids, { caches = caches })
            local decoded = model(second_ids, { caches = caches, attention_mask = mask })
            assert((decoded - expected):abs():max():get() <= tolerance)
        end
    end)

    local exported = opt.hf_tensors(model)
    assert(exported["model.decoder.embed_positions.weight"] ~= nil
        and exported["model.decoder.project_in.weight"] ~= nil)
    local fresh = opt.new(opt.config_from_hf(fixture.config), device)
    opt.load_hf_weights(fresh, exported)
    check.tensor(sm.no_grad(function() return fresh(ids) end),
        fixture.expected.shape, fixture.expected.values, tolerance)

    local function modified(remove_key, add_key)
        local copy = {}
        for key, value in pairs(tensors) do
            if key ~= remove_key then copy[key] = value end
        end
        if add_key then copy[add_key] = tensor({ shape = { 1 }, values = { 0 } }) end
        return copy
    end
    check.fails("missing HF OPT tensor", function()
        opt.load_hf_weights(opt.new(config, device), modified("model.decoder.final_layer_norm.bias"))
    end)
    check.fails("unexpected HF OPT tensor", function()
        opt.load_hf_weights(opt.new(config, device), modified(nil, "model.decoder.layers.0.self_attn.q_proj.extra"))
    end)
    check.fails("missing HF OPT tensor: lm_head.weight", function()
        opt.load_hf_weights(opt.new(config, device), modified("lm_head.weight"))
    end)
    check.fails("shape mismatch", function()
        local wrong = {}
        for key, value in pairs(tensors) do wrong[key] = value end
        wrong["model.decoder.final_layer_norm.bias"] = tensor({ shape = { 7 }, values = { 0, 0, 0, 0, 0, 0, 0 } })
        opt.load_hf_weights(opt.new(config, device), wrong)
    end)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    opt.save_pretrained(model, directory, { overwrite = true })
    local saved = assert(io.open(directory .. "/config.json", "rb"))
    local saved_config = sm.json.decode(saved:read("*a"))
    saved:close()
    assert(saved_config.model_type == "opt" and saved_config.word_embed_proj_dim == 4
        and saved_config.context == 6 and saved_config.init_std == 0.02)
    local loaded = opt.from_pretrained(directory, { device = device })
    check.tensor(sm.no_grad(function() return loaded(ids) end),
        fixture.expected.shape, fixture.expected.values, tolerance)
    local legacy = assert(io.open(directory .. "/config.json", "wb"))
    saved_config.tie_word_embeddings = nil
    assert(legacy:write(sm.json.encode(saved_config)) and legacy:close())
    local legacy_model = opt.from_pretrained(directory, { device = device })
    assert(legacy_model.head.weight ~= legacy_model.embed.weight)
    check.tensor(sm.no_grad(function() return legacy_model(ids) end),
        fixture.expected.shape, fixture.expected.values, tolerance)

    local tied_config = opt.config_from_hf(fixture.config)
    tied_config.tie_word_embeddings = true
    tied_config.layer_norm_elementwise_affine = false
    local tied = opt.new(tied_config, device)
    assert(tied.head.weight == tied.embed.weight)
    local tied_tensors = opt.hf_tensors(tied)
    assert(tied_tensors["lm_head.weight"] == nil and tied_tensors["model.decoder.final_layer_norm.weight"] == nil)
    opt.load_hf_weights(opt.new(tied_config, device), tied_tensors)
    tied_tensors["lm_head.weight"] = tensors["lm_head.weight"]
    check.fails("HF OPT tied head does not match its embeddings", function()
        opt.load_hf_weights(opt.new(tied_config, device), tied_tensors)
    end)
    opt.save_pretrained(tied, directory, { overwrite = true })
    local tied_loaded = opt.from_pretrained(directory, { device = device })
    assert(tied_loaded.head.weight == tied_loaded.embed.weight)
    assert((tied_loaded(ids) - tied(ids)):abs():max():get() <= tolerance)

    -- A Transformers F16 checkpoint is widened before model construction and weight loading.
    local f16_tensors = opt.hf_tensors(tied)
    local embed_name = "model.decoder.embed_tokens.weight"
    f16_tensors[embed_name] = f16_tensors[embed_name]:to("cpu"):cast("float16")
    sm.checkpoint.write_tensors(directory .. "/model.safetensors", f16_tensors, { overwrite = true })
    local file = assert(io.open(directory .. "/config.json", "rb"))
    local f16_config = sm.json.decode(file:read("*a"))
    assert(file:close())
    f16_config.torch_dtype = "float16"
    file = assert(io.open(directory .. "/config.json", "wb"))
    assert(file:write(sm.json.encode(f16_config)) and file:close())
    local widened = opt.from_pretrained(directory, { device = device })
    assert(widened.config.dtype == "float32" and widened.head.weight == widened.embed.weight)
    assert(widened.embed.weight:to("cpu"):get(1, 1) == f16_tensors[embed_name]:get(1, 1))
    assert(os.execute("rm -rf '" .. directory .. "'"))
    check.fails("expected an opt HuggingFace config", function()
        opt.config_from_hf({ model_type = "gptj" })
    end)
    print("PASS " .. device .. " OPT config, HF mapping, NumPy logits, layer/mask paths, KV cache, compiled forward, and persistence")
end
