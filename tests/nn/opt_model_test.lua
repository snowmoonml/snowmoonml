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
    assert(os.execute("rm -rf '" .. directory .. "'"))
    check.fails("expected an opt HuggingFace config", function()
        opt.config_from_hf({ model_type = "gptj" })
    end)
    print("PASS " .. device .. " OPT config, HF mapping, NumPy logits, layer/mask paths, KV cache, compiled forward, and persistence")
end
