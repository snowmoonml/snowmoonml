-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gptj = require("examples.gptj.gptj_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.gptj_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local config = gptj.config_from_hf(fixture.config)
    assert(config.model_type == "gptj" and config.rotary_dim == 2 and config.hidden_size == 8)
    local model = gptj.new(config, device)
    local tensors = {}
    for name, entry in pairs(fixture.tensors) do tensors[name] = tensor(entry) end
    gptj.load_hf_weights(model, tensors)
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
    local combined = sm.concat({ first_logits, second_logits }, 2)
    check.tensor(combined, fixture.expected.shape, fixture.expected.values, tolerance)

    local exported = gptj.hf_tensors(model)
    assert(exported["lm_head.bias"] ~= nil and exported["transformer.h.0.mlp.fc_in.bias"] ~= nil)
    assert(exported["transformer.h.0.attn.q_proj.bias"] == nil)
    local fresh = gptj.new(gptj.config_from_hf(fixture.config), device)
    gptj.load_hf_weights(fresh, exported)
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
    check.fails("missing HF GPT-J tensor", function()
        gptj.load_hf_weights(gptj.new(config, device), modified("transformer.ln_f.bias"))
    end)
    check.fails("unexpected HF GPT-J tensor", function()
        gptj.load_hf_weights(gptj.new(config, device), modified(nil, "transformer.h.0.attn.q_proj.bias"))
    end)
    check.fails("shape mismatch", function()
        local wrong = {}
        for key, value in pairs(tensors) do wrong[key] = value end
        wrong["lm_head.bias"] = tensor({ shape = { 4 }, values = { 0, 0, 0, 0 } })
        gptj.load_hf_weights(gptj.new(config, device), wrong)
    end)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    gptj.save_pretrained(model, directory, { overwrite = true })
    local saved = assert(io.open(directory .. "/config.json", "rb"))
    local saved_config = sm.json.decode(saved:read("*a"))
    saved:close()
    assert(saved_config.model_type == "gptj" and saved_config.rotary_dim == 2
        and saved_config.n_positions == 6 and saved_config.context == 6)
    local loaded = gptj.from_pretrained(directory, { device = device })
    check.tensor(sm.no_grad(function() return loaded(ids) end),
        fixture.expected.shape, fixture.expected.values, tolerance)
    assert(os.execute("rm -rf '" .. directory .. "'"))

    local tied_raw = {}
    for key, value in pairs(fixture.config) do tied_raw[key] = value end
    tied_raw.tie_word_embeddings = true
    local tied = gptj.new(gptj.config_from_hf(tied_raw), device)
    assert(tied.head.weight == tied.embed.weight)
    local tied_tensors = {}
    for key, value in pairs(tensors) do
        if key ~= "lm_head.weight" then tied_tensors[key] = value end
    end
    gptj.load_hf_weights(tied, tied_tensors)
    local tied_logits = sm.no_grad(function() return tied(ids) end)
    assert(tied_logits:shape()[1] == 1 and tied_logits:shape()[2] == 4 and tied_logits:shape()[3] == 5)
    assert(tied_logits:isfinite():all():get()
        and math.abs(tied.head.bias:get(1) - fixture.tensors["lm_head.bias"].values[1]) <= 1e-12)
    check.fails("expected a gptj HuggingFace config", function() gptj.config_from_hf({ model_type = "llama" }) end)
    check.fails("rotary_dim must be an even integer", function()
        local bad = {}
        for key, value in pairs(fixture.config) do bad[key] = value end
        bad.rotary_dim = 3
        gptj.config_from_hf(bad)
    end)
    print("PASS " .. device .. " GPT-J config, HF mapping, NumPy logits, KV cache, compiled forward, and persistence")
end
