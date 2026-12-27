-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local falcon = require("examples.falcon.falcon_model")
local check = require("tests.check")
local fixtures = require("tests.fixtures.falcon_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local function copy_table(source)
        local result = {}
        for key, value in pairs(source) do result[key] = value end
        return result
    end
    local tolerance = device == "cuda" and 1e-9 or 1e-10
    for _, name in ipairs({ "rotary", "alibi" }) do
        local fixture = fixtures[name]
        local config = falcon.config_from_hf(fixture.config)
        if name == "rotary" then
            assert(config.alibi == false and config.multi_query == true and config.num_kv_heads == 1)
            assert(config.tie_word_embeddings == true and config.bias == false)
        else
            assert(config.alibi == true and config.multi_query == false and config.num_kv_heads == 3)
            assert(config.tie_word_embeddings == false and config.bias == true and config.parallel_attn == false)
        end
        local model = falcon.new(config, device)
        local tensors = {}
        for key, entry in pairs(fixture.tensors) do tensors[key] = tensor(entry) end
        falcon.load_hf_weights(model, tensors)
        local ids = sm.indices(fixture.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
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
                caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_kv_heads,
                    key_depth = config.head_dim, value_depth = config.head_dim,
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

        local exported = falcon.hf_tensors(model)
        assert(exported["transformer.word_embeddings.weight"] ~= nil)
        assert(exported["transformer.h.0.self_attention.query_key_value.weight"] ~= nil)
        if name == "rotary" then
            assert(exported["lm_head.weight"] == nil)
        else
            assert(exported["lm_head.weight"] ~= nil)
        end
        local fresh = falcon.new(falcon.config_from_hf(fixture.config), device)
        falcon.load_hf_weights(fresh, exported)
        check.tensor(sm.no_grad(function() return fresh(ids) end),
            fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

        local bare = {}
        for key, value in pairs(exported) do
            if key:sub(1, 12) == "transformer." then bare[key:sub(13)] = value else bare[key] = value end
        end
        local bare_model = falcon.new(falcon.config_from_hf(fixture.config), device)
        falcon.load_hf_weights(bare_model, bare)
        check.tensor(sm.no_grad(function() return bare_model(ids) end),
            fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)

        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        falcon.save_pretrained(model, directory)
        local restored = falcon.from_pretrained(directory, { device = device })
        assert(restored.config.context == fixture.config.context and restored.config.alibi == fixture.config.alibi)
        check.tensor(sm.no_grad(function() return restored(ids) end),
            fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
        check.fails("unknown Falcon from_pretrained option", function()
            falcon.from_pretrained(directory, { extra = true })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))

        if name == "alibi" then
            local missing = copy_table(tensors)
            missing["lm_head.weight"] = nil
            check.fails("missing HF Falcon tensor: transformer.lm_head.weight", function()
                falcon.load_hf_weights(falcon.new(config, device), missing)
            end)
            local untied = falcon.new(config, device)
            falcon.load_hf_weights(untied, tensors)
            check.tensor(sm.no_grad(function() return untied(ids) end),
                fixture.expected.logits.shape, fixture.expected.logits.values, tolerance)
        else
            local tied_tensors = copy_table(tensors)
            tied_tensors["lm_head.weight"] = tied_tensors["transformer.word_embeddings.weight"]
            local tied_model = falcon.new(config, device)
            falcon.load_hf_weights(tied_model, tied_tensors)
            local mismatch = copy_table(tied_tensors)
            mismatch["lm_head.weight"] = sm.zeros({ 5, 4 }, { device = device, dtype = "float64" })
            check.fails("tied output weight does not match", function()
                falcon.load_hf_weights(falcon.new(config, device), mismatch)
            end)
            local untied_config = copy_table(fixture.config)
            untied_config.tie_word_embeddings = false
            local untied = falcon.new(falcon.config_from_hf(untied_config), device)
            check.fails("missing HF Falcon tensor: transformer.lm_head.weight", function()
                falcon.load_hf_weights(untied, tensors)
            end)
        end
    end

    do
        local gqa_config = falcon.config_from_hf({
            model_type = "falcon", vocab_size = 9, hidden_size = 8, num_hidden_layers = 2,
            num_attention_heads = 4, num_kv_heads = 2, new_decoder_architecture = true,
            multi_query = false, parallel_attn = false, bias = false, max_position_embeddings = 8,
            context = 8, dtype = "float32", seed = 47, tie_word_embeddings = false,
        })
        local model = falcon.new(gqa_config, "cpu")
        local exported = falcon.hf_tensors(model)
        local fresh = falcon.new(falcon.config_from_hf({
            model_type = "falcon", vocab_size = 9, hidden_size = 8, num_hidden_layers = 2,
            num_attention_heads = 4, num_kv_heads = 2, new_decoder_architecture = true,
            multi_query = false, parallel_attn = false, bias = false, max_position_embeddings = 8,
            context = 8, dtype = "float32", seed = 47, tie_word_embeddings = false,
        }), "cpu")
        falcon.load_hf_weights(fresh, exported)
        local ids = sm.indices({ 1, 3, 5, 7 }, { 1, 4 }, { device = "cpu" })
        local expected = model(ids)
        check.tensor(fresh(ids), expected:shape(), expected:to_table({ flat = true }), 0)
        local compiled = sm.jit(model)
        check.tensor(compiled(ids), expected:shape(), expected:to_table({ flat = true }), 1e-6)
        local function make_caches()
            local caches = {}
            for layer = 1, 2 do
                caches[layer] = sm.nn.KVCache({ batch = 1, heads = 2, key_depth = 2, value_depth = 2,
                    capacity = 8, device = "cpu", dtype = "float32" })
            end
            return caches
        end
        local first_ids = sm.indices({ 1, 3 }, { 1, 2 }, { device = "cpu" })
        local second_ids = sm.indices({ 5, 7 }, { 1, 2 }, { device = "cpu" })
        local full_caches = make_caches()
        local first = sm.no_grad(function() return model(first_ids, { caches = full_caches }) end)
        local second = sm.no_grad(function() return model(second_ids, { caches = full_caches }) end)
        check.tensor(sm.concat({ first, second }, 2), expected:shape(), expected:to_table({ flat = true }), 1e-6)
    end

    do
        local linear_config = falcon.config_from_hf({
            model_type = "falcon", vocab_size = 7, hidden_size = 4, num_hidden_layers = 1,
            num_attention_heads = 2, max_position_embeddings = 8, context = 8,
            rope_scaling = { type = "linear", factor = 2 }, dtype = "float64", seed = 51,
        })
        local model = falcon.new(linear_config, "cpu")
        local ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = "cpu" })
        local logits = model(ids)
        assert(logits:isfinite():all():get())
        local compiled = sm.jit(model)(ids)
        assert((logits - compiled):abs():max():get() <= 1e-10)
        check.fails("Falcon rope_scaling dynamic is unsupported", function()
            falcon.config_from_hf({
                model_type = "falcon", vocab_size = 7, hidden_size = 4, num_hidden_layers = 1,
                num_attention_heads = 2, rope_scaling = { type = "dynamic", factor = 2 },
            })
        end)
        check.fails("requires rotary attention", function()
            falcon.config_from_hf({
                model_type = "falcon", vocab_size = 7, hidden_size = 4, num_hidden_layers = 1,
                num_attention_heads = 2, alibi = true, rope_scaling = { type = "linear", factor = 2 },
            })
        end)
        check.fails("multi_query=false requires num_kv_heads", function()
            falcon.config_from_hf({
                model_type = "falcon", vocab_size = 7, hidden_size = 4, num_hidden_layers = 1,
                num_attention_heads = 2, multi_query = false, num_kv_heads = 1,
            })
        end)
        check.fails("hidden_size must be divisible", function()
            falcon.config_from_hf({
                model_type = "falcon", vocab_size = 7, hidden_size = 5, num_hidden_layers = 1,
                num_attention_heads = 2,
            })
        end)
    end

    do
        local dropout_config = copy_table(fixtures.rotary.config)
        dropout_config.hidden_dropout = 0.25
        dropout_config.attention_dropout = 0.25
        local dropout_model = falcon.new(falcon.config_from_hf(dropout_config), device)
        local tensors = {}
        for key, entry in pairs(fixtures.rotary.tensors) do tensors[key] = tensor(entry) end
        falcon.load_hf_weights(dropout_model, tensors)
        dropout_model:eval()
        local ids = sm.indices(fixtures.rotary.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
        check.tensor(sm.no_grad(function() return dropout_model(ids) end),
            fixtures.rotary.expected.logits.shape, fixtures.rotary.expected.logits.values, tolerance)
        dropout_model:train(true)
        local trained = sm.no_grad(function() return dropout_model(ids) end)
        assert(trained:isfinite():all():get())
        assert((trained - sm.tensor(fixtures.rotary.expected.logits.values,
            fixtures.rotary.expected.logits.shape, { device = device, dtype = "float64" })):abs():max():get() > 1e-6)
    end

    local model = falcon.new(falcon.config_from_hf(fixtures.rotary.config), device)
    local ids = sm.indices(fixtures.rotary.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
    check.fails("attention_mask must have shape", function()
        model(ids, { attention_mask = sm.zeros({ 2, 4 }, { device = device, dtype = "float64" }) })
    end)
    check.fails("unknown Falcon forward option", function()
        model(ids, { position_ids = ids })
    end)
    check.fails("input exceeds context", function()
        model(sm.indices({ 1, 2, 3, 4, 1, 2, 3 }, { 1, 7 }, { device = device, dtype = "int64" }))
    end)
    local conflicting = copy_table(fixtures.rotary.config)
    conflicting.num_attention_heads = 3
    conflicting.n_head = 2
    check.fails("aliases disagree", function() falcon.config_from_hf(conflicting) end)
    print("PASS " .. device .. " Falcon rotary/ALiBi config, HF mapping, NumPy logits, masks, KV cache, GQA, compiled forward, and persistence")
end
