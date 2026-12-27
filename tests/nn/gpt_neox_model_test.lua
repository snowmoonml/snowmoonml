-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nx = require("examples.gpt_neox.gpt_neox_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.gpt_neox_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local function copy_table(source)
        local result = {}
        for key, value in pairs(source) do result[key] = value end
        return result
    end
    local config = nx.config_from_hf(fixture.config)
    assert(config.model_type == "gpt_neox" and config.rotary_pct == 0.5 and config.use_parallel_residual)
    local model = nx.new(config, device)
    local tensors = {}
    for name, entry in pairs(fixture.tensors) do tensors[name] = tensor(entry) end
    nx.load_hf_weights(model, tensors)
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

    local caches = {}
    for layer = 1, config.num_hidden_layers do
        caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_attention_heads,
            key_depth = config.hidden_size / config.num_attention_heads,
            value_depth = config.hidden_size / config.num_attention_heads,
            capacity = config.context, device = device, dtype = config.dtype })
    end
    local first_ids = sm.indices({ fixture.inputs.ids[1], fixture.inputs.ids[2] }, { 1, 2 },
        { device = device, dtype = "int64" })
    local second_ids = sm.indices({ fixture.inputs.ids[3], fixture.inputs.ids[4] }, { 1, 2 },
        { device = device, dtype = "int64" })
    local first = sm.no_grad(function() return model(first_ids, { caches = caches }) end)
    local second = sm.no_grad(function() return model(second_ids, { caches = caches }) end)
    check.tensor(sm.concat({ first, second }, 2),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local exported = nx.hf_tensors(model)
    assert(exported["gpt_neox.embed_in.weight"] ~= nil and exported["embed_out.weight"] ~= nil)
    assert(exported["gpt_neox.layers.0.attention.query_key_value.bias"] ~= nil)
    local fresh = nx.new(nx.config_from_hf(fixture.config), device)
    nx.load_hf_weights(fresh, exported)
    check.tensor(sm.no_grad(function() return fresh(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local bare = {}
    for name, value in pairs(exported) do
        if name:sub(1, 9) == "gpt_neox." then bare[name:sub(10)] = value end
    end
    bare["embed_out.weight"] = exported["embed_out.weight"]
    local bare_model = nx.new(nx.config_from_hf(fixture.config), device)
    nx.load_hf_weights(bare_model, bare)
    check.tensor(sm.no_grad(function() return bare_model(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

    local tied_config = copy_table(fixture.config)
    tied_config.tie_word_embeddings = true
    local tied = nx.new(nx.config_from_hf(tied_config), device)
    local tied_tensors = copy_table(tensors)
    tied_tensors["embed_out.weight"] = tied_tensors["gpt_neox.embed_in.weight"]
    nx.load_hf_weights(tied, tied_tensors)
    local tied_export = nx.hf_tensors(tied)
    assert(tied_export["embed_out.weight"]:eq(tied_export["gpt_neox.embed_in.weight"]):all():get())
    local missing_out = copy_table(tied_tensors)
    missing_out["embed_out.weight"] = nil
    nx.load_hf_weights(tied, missing_out)
    local mismatch = copy_table(tied_tensors)
    mismatch["embed_out.weight"] = tensors["embed_out.weight"]
    check.fails("tied output weight does not match", function() nx.load_hf_weights(tied, mismatch) end)

    local sequential_config = copy_table(fixture.config)
    sequential_config.use_parallel_residual = false
    sequential_config.hidden_act = "gelu_new"
    local sequential = nx.new(nx.config_from_hf(sequential_config), device)
    local sequential_export = nx.hf_tensors(sequential)
    nx.load_hf_weights(sequential, sequential_export)
    local sequential_logits = sequential(ids)
    assert(sequential_logits:isfinite():all():get())
    local sequential_compiled = sm.jit(sequential)(ids)
    assert((sequential_logits - sequential_compiled):abs():max():get() <= tolerance)

    local function modified(remove_key, add_key)
        local copy = {}
        for key, value in pairs(tensors) do
            if key ~= remove_key then copy[key] = value end
        end
        if add_key then copy[add_key] = tensor({ shape = { 1 }, values = { 0 } }) end
        return copy
    end
    check.fails("missing HF GPT-NeoX tensor", function()
        nx.load_hf_weights(nx.new(config, device), modified("gpt_neox.layers.0.mlp.dense_h_to_4h.bias"))
    end)
    check.fails("unexpected HF GPT-NeoX tensor", function()
        nx.load_hf_weights(nx.new(config, device), modified(nil, "gpt_neox.layers.0.extra"))
    end)
    check.fails("checkpoint shape mismatch", function()
        local bad = copy_table(tensors)
        bad["gpt_neox.layers.0.attention.dense.weight"] =
            tensor({ shape = { 2, 2 }, values = { 1, 2, 3, 4 } })
        nx.load_hf_weights(nx.new(config, device), bad)
    end)
    check.fails("attention_mask must have shape", function()
        model(ids, { attention_mask = sm.zeros({ 2, 4 }, { device = device, dtype = "float64" }) })
    end)

    local directory = os.tmpname()
    os.remove(directory)
    assert(os.execute("mkdir -p '" .. directory .. "'"))
    nx.save_pretrained(model, directory)
    local restored = nx.from_pretrained(directory, { device = device })
    assert(restored.config.rotary_pct == 0.5 and restored.config.use_parallel_residual == true
        and restored.config.context == fixture.config.context)
    check.tensor(sm.no_grad(function() return restored(ids) end),
        fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
    check.fails("unknown GPT-NeoX from_pretrained option", function()
        nx.from_pretrained(directory, { extra = true })
    end)
    assert(os.execute("rm -rf '" .. directory .. "'"))

    local pythia_directory = os.getenv("SNOWMOON_PYTHIA14M_DIR")
    if pythia_directory ~= nil and pythia_directory ~= "" then
        local pythia = require("tests.fixtures.pythia14m_reference")
        local real = nx.from_pretrained(pythia_directory, { device = device })
        assert(real.config.vocab_size == 50304 and real.config.hidden_size == 128
            and real.config.num_hidden_layers == 6 and real.config.dtype == "float32")
        local real_ids = sm.indices(pythia.input_ids, { 1, #pythia.input_ids },
            { device = device, dtype = "int64" })
        local real_logits = sm.no_grad(function() return real(real_ids) end)
        assert(table.concat(real_logits:shape(), "x") == "1x4x50304")
        assert(real_logits:isfinite():all():get())
        local last_row = real_logits:select(1, 1):select(1, #pythia.input_ids)
        for index, position in ipairs(pythia.positions) do
            local actual = last_row:select(1, position + 1):item()
            local expected = pythia.row4_values[index]
            assert(math.abs(actual - expected) <= 1e-3,
                ("Pythia-14M logit at column %d: expected %.8f, got %.8f"):format(
                    position, expected, actual))
        end
        local top = last_row:max():get()
        assert(math.abs(top - pythia.top1_score) <= 1e-3,
            ("Pythia-14M top logit: expected %.8f, got %.8f"):format(pythia.top1_score, top))
        print("PASS " .. device .. " Pythia-14M real pretrained NumPy parity")
    end

    print("PASS " .. device .. " GPT-NeoX config, HF mapping, NumPy logits, masks, KV cache, compiled forward, and persistence")
end
