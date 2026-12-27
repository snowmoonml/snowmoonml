-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local files = require("snowmoon.core.checkpoint_file")
local check = require("tests.check")

return function(device)
    local config = {
        vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 2,
        max_positions = 8, window_size = 8, context = 6, seed = 41,
    }
    local model = gpt_neo.new(config, device)
    local function values(shape, offset)
        local count = 1
        for _, extent in ipairs(shape) do count = count * extent end
        local data = {}
        for index = 1, count do
            data[index] = ((index * 7 + offset) % 19 - 9) / 40
        end
        return sm.tensor(data, shape, { device = device, dtype = "float32" })
    end
    local tensors, offset = {}, 1
    local function put(key, shape)
        tensors[key] = values(shape, offset)
        offset = offset + 3
    end
    put("transformer.wte.weight", { 7, 4 })
    put("transformer.wpe.weight", { 8, 4 })
    for layer = 0, 1 do
        local prefix = "transformer.h." .. layer
        put(prefix .. ".ln_1.weight", { 4 })
        put(prefix .. ".ln_1.bias", { 4 })
        put(prefix .. ".ln_2.weight", { 4 })
        put(prefix .. ".ln_2.bias", { 4 })
        put(prefix .. ".attn.attention.q_proj.weight", { 4, 4 })
        put(prefix .. ".attn.attention.k_proj.weight", { 4, 4 })
        put(prefix .. ".attn.attention.v_proj.weight", { 4, 4 })
        put(prefix .. ".attn.attention.out_proj.weight", { 4, 4 })
        put(prefix .. ".attn.attention.out_proj.bias", { 4 })
        put(prefix .. ".mlp.c_fc.weight", { 16, 4 })
        put(prefix .. ".mlp.c_fc.bias", { 16 })
        put(prefix .. ".mlp.c_proj.weight", { 4, 16 })
        put(prefix .. ".mlp.c_proj.bias", { 4 })
    end
    put("transformer.ln_f.weight", { 4 })
    put("transformer.ln_f.bias", { 4 })
    put("lm_head.weight", { 7, 4 })
    gpt_neo.load_hf_weights(model, tensors)

    local ids = sm.indices({ 1, 2, 3, 4, 5 }, { 1, 5 }, { device = device })
    local full = sm.no_grad(function() return model(ids) end)
    assert(full:shape()[1] == 1 and full:shape()[2] == 5 and full:shape()[3] == 7)
    assert(full:isfinite():all():get(), "synthetic GPT-Neo produced non-finite logits")
    local compiled = sm.jit(model)
    local compiled_full = compiled(ids)
    assert((compiled_full - full):abs():max():get() <= (device == "cuda" and 2e-4 or 1e-5),
        "compiled GPT-Neo logits differ from eager")

    local explicit_positions = sm.indices({ 1, 2, 3, 4, 5 }, { 1, 5 }, { device = device })
    local explicit = sm.no_grad(function()
        return model(ids, { position_ids = explicit_positions })
    end)
    assert((explicit - full):abs():max():get() <= 1e-6,
        "GPT-Neo explicit default position_ids changed logits")
    check.fails("position_ids must be an integer tensor", function()
        model(ids, { position_ids = sm.tensor({ 1, 2, 3, 4, 5 }, { 1, 5 }, { device = device }) })
    end)
    check.fails("position_ids expects [batch, time]", function()
        model(ids, { position_ids = sm.indices({ 1, 2, 3, 4, 5 }, { 5 }, { device = device }) })
    end)

    local function caches()
        local result = {}
        for index = 1, 2 do
            result[index] = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 6,
                key_depth = 2, value_depth = 2, device = device })
        end
        return result
    end
    local active = caches()
    local chunk_one = sm.no_grad(function()
        return model(ids:slice(2, 1, 2), { caches = active })
    end)
    local chunk_two = sm.no_grad(function()
        return model(ids:slice(2, 3, 4), { caches = active })
    end)
    local last = sm.no_grad(function()
        return model(ids:slice(2, 5, 5), { caches = active })
    end)
    local tolerance = device == "cuda" and 1e-4 or 1e-5
    local cached = sm.concat({ chunk_one, chunk_two, last }, 2)
    assert((cached - full):abs():max():get() <= tolerance,
        "GPT-Neo cached chunks differ from full forward")
    active[1]:reset()
    active[2]:reset()
    local reset = sm.no_grad(function()
        return model(ids:slice(2, 1, 2), { caches = active })
    end)
    assert((reset - full:slice(2, 1, 2)):abs():max():get() <= tolerance,
        "GPT-Neo cache reset changed prefix logits")

    do
        local batch_ids = sm.concat({ ids, ids }, 1)
        local reference = model(batch_ids):slice(2, 5, 5)
        local projected = model(batch_ids, { last_logits_only = true })
        assert(projected:shape()[1] == 2 and projected:shape()[2] == 1 and projected:shape()[3] == 7)
        assert((projected - reference):abs():max():get() <= tolerance, "GPT-Neo last logits differ from dense")
        local parameters = model:parameters()
        local optimizer = sm.optim.AdamW(parameters)
        reference:sum():backward()
        local gradients = {}
        for index, parameter in ipairs(parameters) do gradients[index] = parameter.grad:clone() end
        optimizer:zero_grad()
        projected:sum():backward()
        for index, parameter in ipairs(parameters) do
            assert((parameter.grad - gradients[index]):abs():max():get() <= tolerance,
                "GPT-Neo last-logit gradient differs from dense")
        end
        optimizer:zero_grad()
        local suffix_caches = caches()
        local last_prefill, next_token = sm.no_grad(function()
            local logits = model(ids:slice(2, 1, 4), { caches = suffix_caches, last_logits_only = true })
            return logits, model(ids:slice(2, 5, 5), { caches = suffix_caches, last_logits_only = true })
        end)
        assert((last_prefill - full:slice(2, 4, 4)):abs():max():get() <= tolerance)
        assert((next_token - full:slice(2, 5, 5)):abs():max():get() <= tolerance)
        for _, cache in ipairs(suffix_caches) do assert(cache:length() == 5) end
        check.fails("last_logits_only must be a boolean", function()
            model(ids, { last_logits_only = 1 })
        end)
    end

    do
        local batch_ids = sm.indices({ 1, 2, 3, 4, 5, 2, 3, 7, 7, 7 }, { 2, 5 }, { device = device })
        local padding = sm.tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1 }, { 2, 5 },
            { device = device, dtype = "float32" })
        local padded = sm.no_grad(function() return model(batch_ids, { padding_mask = padding }) end)
        local row_one = sm.no_grad(function() return model(batch_ids:slice(1, 1, 1)) end)
        local row_two = sm.no_grad(function() return model(batch_ids:slice(1, 2, 2):slice(2, 1, 3)) end)
        assert((padded:select(1, 1) - row_one:select(1, 1)):abs():max():get() <= tolerance,
            "padded batch row 1 logits differ from unpadded forward")
        assert((padded:select(1, 2):slice(1, 1, 3) - row_two:select(1, 1)):abs():max():get() <= tolerance,
            "padded batch row 2 valid prefix differs from unpadded forward")
        local batch_caches, chunks = {}, {}
        for index = 1, 2 do
            batch_caches[index] = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 6,
                key_depth = 2, value_depth = 2, device = device })
        end
        chunks[1] = sm.no_grad(function()
            return model(batch_ids:slice(2, 1, 2), { caches = batch_caches,
                padding_mask = padding:slice(2, 1, 2) })
        end)
        for position = 3, 5 do
            chunks[#chunks + 1] = sm.no_grad(function()
                return model(batch_ids:slice(2, position, position), { caches = batch_caches,
                    padding_mask = padding:slice(2, 1, position) })
            end)
        end
        local cached_padded = sm.concat(chunks, 2)
        assert((cached_padded - padded):abs():max():get() <= tolerance,
            "padded cached chunks differ from full padded forward")
        check.fails("GPT-Neo padding_mask must be an FP32 tensor", function()
            model(batch_ids:slice(2, 1, 1), { padding_mask = sm.tensor({ 0, 0 }, { 2, 1 }, { device = device, dtype = "int32" }) })
        end)
        check.fails("GPT-Neo padding_mask expects [batch, total_length]", function()
            model(batch_ids:slice(2, 1, 1), { padding_mask = padding })
        end)
    end

    do
        local tied = {}
        for key, value in pairs(tensors) do tied[key] = value end
        tied["lm_head.weight"] = nil
        local tied_model = gpt_neo.new(config, device)
        gpt_neo.load_hf_weights(tied_model, tied)
        local reference_model = gpt_neo.new(config, device)
        local explicit = {}
        for key, value in pairs(tensors) do explicit[key] = value end
        explicit["lm_head.weight"] = tensors["transformer.wte.weight"]
        gpt_neo.load_hf_weights(reference_model, explicit)
        local tied_logits = sm.no_grad(function() return tied_model(ids) end)
        local reference_logits = sm.no_grad(function() return reference_model(ids) end)
        assert((tied_logits - reference_logits):abs():max():get() <= tolerance,
            "tied lm_head fallback differs from explicit embedding head weights")
        local missing_both = {}
        for key, value in pairs(tied) do missing_both[key] = value end
        missing_both["transformer.wte.weight"] = nil
        check.fails("missing HF GPT-Neo tensor: transformer.wte.weight", function()
            gpt_neo.load_hf_weights(gpt_neo.new(config, device), missing_both)
        end)
    end

    local mismatched = caches()
    sm.no_grad(function() model(ids:slice(2, 1, 2), { caches = mismatched }) end)
    mismatched[2]:reset()
    check.fails("equal populated lengths", function()
        sm.no_grad(function() model(ids:slice(2, 3, 3), { caches = mismatched }) end)
    end)
    local too_small = caches()
    for index = 1, 2 do too_small[index] = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 3,
        key_depth = 2, value_depth = 2, device = device }) end
    check.fails("capacity must cover the model context", function()
        sm.no_grad(function() model(ids:slice(2, 1, 1), { caches = too_small }) end)
    end)
    check.fails("unknown GPT-Neo forward option", function()
        model(ids:slice(2, 1, 1), { other = true })
    end)
    check.fails("context must not exceed", function()
        gpt_neo.new({ vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_positions = 8, window_size = 4, context = 9 }, device)
    end)
    local missing = {}
    for key, value in pairs(tensors) do missing[key] = value end
    missing["transformer.h.0.ln_1.weight"] = nil
    check.fails("missing HF GPT-Neo tensor", function() gpt_neo.load_hf_weights(model, missing) end)
    local extra = {}
    for key, value in pairs(tensors) do extra[key] = value end
    extra["transformer.h.0.bias"] = values({ 4 }, 2)
    check.fails("unexpected HF GPT-Neo tensor", function() gpt_neo.load_hf_weights(model, extra) end)
    local wrong = {}
    for key, value in pairs(tensors) do wrong[key] = value end
    wrong["transformer.h.0.mlp.c_proj.bias"] = values({ 3 }, 2)
    check.fails("shape mismatch", function() gpt_neo.load_hf_weights(model, wrong) end)
    do
        local exported = gpt_neo.hf_tensors(model)
        local reloaded = gpt_neo.new(config, device)
        gpt_neo.load_hf_weights(reloaded, exported)
        local reloaded_logits = sm.no_grad(function() return reloaded(ids) end)
        assert((reloaded_logits - full):abs():max():get() <= tolerance)
    end

    for _, name in ipairs({ "gelu", "relu", "silu" }) do
        local variant_config = {}
        for key, value in pairs(config) do variant_config[key] = value end
        variant_config.activation_function = name
        local variant = gpt_neo.new(variant_config, device)
        assert(variant._blocks[1].activation_function == name)
        gpt_neo.load_hf_weights(variant, tensors)
        local variant_logits = sm.no_grad(function() return variant(ids) end)
        assert(variant_logits:isfinite():all():get(), "GPT-Neo " .. name .. " produced non-finite logits")
        local mapped = gpt_neo.config_from_hf({
            model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_position_embeddings = 8, activation_function = name,
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0,
        })
        assert(mapped.activation_function == name)
    end
    do
        local custom_config = {}
        for key, value in pairs(config) do custom_config[key] = value end
        custom_config.intermediate_size = 6
        local custom = gpt_neo.new(custom_config, device)
        assert(custom.config.intermediate_size == 6)
        local custom_tensors = gpt_neo.hf_tensors(custom)
        local custom_loaded = gpt_neo.new(custom_config, device)
        gpt_neo.load_hf_weights(custom_loaded, custom_tensors)
        local custom_logits = sm.no_grad(function() return custom_loaded(ids) end)
        assert(custom_logits:isfinite():all():get())
        local mapped = gpt_neo.config_from_hf({
            model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 2,
            max_position_embeddings = 8, intermediate_size = 6, activation_function = "gelu_new",
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0,
        })
        assert(mapped.intermediate_size == 6)
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        gpt_neo.save_pretrained(custom, directory)
        local reloaded = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        assert(reloaded.config.intermediate_size == 6)
        assert((sm.no_grad(function() return reloaded(ids) end) - custom_logits):abs():max():get() <= tolerance)
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("GPT-Neo intermediate_size", function()
            gpt_neo.new({ vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
                max_positions = 8, intermediate_size = 0 }, device)
        end)
    end
    do
        local alias = gpt_neo.config_from_hf({
            model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_position_embeddings = 8, activation_function = "gelu_pytorch_tanh",
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0,
        })
        assert(alias.activation_function == "gelu_new")
        local alias_model = gpt_neo.new(alias, device)
        assert(alias_model._blocks[1].activation_function == "gelu_new")
    end
    check.fails("expected gelu_new, gelu, gelu_pytorch_tanh, relu, or silu activation", function()
        gpt_neo.config_from_hf({ model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2,
            num_layers = 1, max_position_embeddings = 8, activation_function = "tanh",
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0 })
    end)
    check.fails("expected a gpt_neo HuggingFace config", function()
        gpt_neo.config_from_hf({ model_type = "gpt2" })
    end)
    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        gpt_neo.save_pretrained(model, directory)
        local path = directory .. "/config.json"
        local config_file = assert(io.open(path, "rb"))
        local content = config_file:read("*a")
        config_file:close()
        local replaced, count = content:gsub('"intermediate_size":' .. tostring(model.config.intermediate_size),
            '"intermediate_size":null')
        assert(count == 1)
        config_file = assert(io.open(path, "wb"))
        config_file:write(replaced)
        config_file:close()
        local loaded = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        assert(loaded.config.intermediate_size == 4 * model.config.hidden_size,
            "JSON-null intermediate_size must default to 4 * hidden_size")
        assert((sm.no_grad(function() return loaded(ids) end) - full):abs():max():get() <= tolerance)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        local cpu_tensors = {}
        for key, value in pairs(tensors) do
            if key ~= "lm_head.weight" then cpu_tensors[key] = value:to("cpu") end
        end
        sm.checkpoint.write_tensors(directory .. "/model.safetensors", cpu_tensors)
        local config_file = assert(io.open(directory .. "/config.json", "wb"))
        config_file:write([[{"model_type":"gpt_neo","vocab_size":7,"hidden_size":4,"num_heads":2,]] ..
            [["num_layers":2,"max_position_embeddings":8,"window_size":8,]] ..
            [["activation_function":"gelu_new","attention_dropout":0,"resid_dropout":0,"embed_dropout":0,]] ..
            [["layer_norm_epsilon":0.00001,"attention_layers":["global","local"]}]])
        config_file:close()
        local loaded = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        assert(loaded.config.tie_word_embeddings and loaded.wte.weight == loaded.lm_head.weight,
            "from_pretrained should tie the GPT-Neo output head to token embeddings")
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        local expected_tensors = {}
        for key, value in pairs(tensors) do expected_tensors[key] = value end
        expected_tensors["lm_head.weight"] = tensors["transformer.wte.weight"]
        local expected_model = gpt_neo.new(config, device)
        gpt_neo.load_hf_weights(expected_model, expected_tensors)
        local expected_logits = sm.no_grad(function() return expected_model(ids) end)
        assert((loaded_logits - expected_logits):abs():max():get() <= tolerance,
            "from_pretrained logits differ from direct loading")
        assert(os.remove(directory .. "/model.safetensors"))
        sm.checkpoint.write_tensors(directory .. "/model.safetensors.index.json", cpu_tensors,
            { max_shard_size = 512 })
        local sharded = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        local sharded_logits = sm.no_grad(function() return sharded(ids) end)
        assert((sharded_logits - expected_logits):abs():max():get() <= tolerance,
            "from_pretrained sharded index logits differ from direct loading")
        check.fails("unknown GPT-Neo from_pretrained option", function()
            gpt_neo.from_pretrained(directory, { extra = true })
        end)
        check.fails("cannot read GPT-Neo weights", function()
            gpt_neo.from_pretrained(directory, { device = device, weights = "missing.safetensors" })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        local written = gpt_neo.save_pretrained(model, directory)
        assert(written == directory .. "/model.safetensors")
        local loaded = gpt_neo.from_pretrained(directory, { device = device })
        assert(loaded.config.activation_function == model.config.activation_function)
        assert(loaded.config.window_size == model.config.window_size)
        assert((sm.no_grad(function() return loaded(ids) end) - full):abs():max():get() <= tolerance)
        local replacement_config = {}
        for key, value in pairs(config) do replacement_config[key] = value end
        replacement_config.seed = config.seed + 1
        replacement_config.context = config.context + 1
        local replacement = gpt_neo.new(replacement_config, device)
        local expected = sm.no_grad(function() return replacement(ids) end)
        assert((expected - full):abs():max():get() > tolerance)
        local sharded_path = gpt_neo.save_pretrained(replacement, directory, { max_shard_size = 512, overwrite = true })
        assert(sharded_path == directory .. "/model.safetensors.index.json")
        local sharded_loaded = gpt_neo.from_pretrained(directory, { device = device })
        assert(sharded_loaded.config.context == replacement_config.context)
        assert((sm.no_grad(function() return sharded_loaded(ids) end) - expected):abs():max():get() <= tolerance,
            "default GPT-Neo load must select the replacement sharded weights")
        gpt_neo.save_pretrained(model, directory, { overwrite = true })
        local monolithic = gpt_neo.from_pretrained(directory, { device = device })
        assert(monolithic.config.context == model.config.context)
        assert((sm.no_grad(function() return monolithic(ids) end) - full):abs():max():get() <= tolerance)
        assert(not files.exists(sharded_path), "monolithic GPT-Neo replacement left the old canonical index")
        check.fails("unknown GPT-Neo save_pretrained option", function()
            gpt_neo.save_pretrained(model, directory, { extra = true })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    do
        local local_config = {
            vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
            max_positions = 8, window_size = 2, context = 6, seed = 43,
            attention_layers = { "local" },
        }
        local local_model = gpt_neo.new(local_config, device)
        local local_tensors, next_offset = {}, 1
        local function put_local(key, shape)
            local count = 1
            for _, extent in ipairs(shape) do count = count * extent end
            local data = {}
            for index = 1, count do
                data[index] = ((index * 5 + next_offset) % 17 - 8) / 41
            end
            local_tensors[key] = sm.tensor(data, shape, { device = device, dtype = "float32" })
            next_offset = next_offset + 2
        end
        put_local("transformer.wte.weight", { 7, 4 })
        put_local("transformer.wpe.weight", { 8, 4 })
        for _, suffix in ipairs({ "ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias" }) do
            put_local("transformer.h.0." .. suffix, { 4 })
        end
        put_local("transformer.h.0.attn.attention.q_proj.weight", { 4, 4 })
        put_local("transformer.h.0.attn.attention.k_proj.weight", { 4, 4 })
        put_local("transformer.h.0.attn.attention.v_proj.weight", { 4, 4 })
        put_local("transformer.h.0.attn.attention.out_proj.weight", { 4, 4 })
        put_local("transformer.h.0.attn.attention.out_proj.bias", { 4 })
        put_local("transformer.h.0.mlp.c_fc.weight", { 16, 4 })
        put_local("transformer.h.0.mlp.c_fc.bias", { 16 })
        put_local("transformer.h.0.mlp.c_proj.weight", { 4, 16 })
        put_local("transformer.h.0.mlp.c_proj.bias", { 4 })
        put_local("transformer.ln_f.weight", { 4 })
        put_local("transformer.ln_f.bias", { 4 })
        put_local("lm_head.weight", { 7, 4 })
        gpt_neo.load_hf_weights(local_model, local_tensors)
        local sequence = sm.indices({ 2, 3, 4, 5, 6 }, { 1, 5 }, { device = device })
        local local_full = sm.no_grad(function() return local_model(sequence) end)
        local changed = sm.indices({ 1, 3, 4, 5, 6 }, { 1, 5 }, { device = device })
        local changed_full = sm.no_grad(function() return local_model(changed) end)
        local positional_tolerance = device == "cuda" and 1e-4 or 1e-5
        assert((local_full:select(1, 1):select(1, 1) - changed_full:select(1, 1):select(1, 1))
            :abs():max():get() > positional_tolerance, "local window ignored changed current token")
        assert((local_full:select(1, 1):slice(1, 3, 5) - changed_full:select(1, 1):slice(1, 3, 5))
            :abs():max():get() <= positional_tolerance,
            "local window leaked a token older than window_size")
        local local_caches = {}
        local_caches[1] = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 6,
            key_depth = 2, value_depth = 2, device = device })
        local first_chunk = sm.no_grad(function()
            return local_model(sequence:slice(2, 1, 2), { caches = local_caches })
        end)
        local second_chunk = sm.no_grad(function()
            return local_model(sequence:slice(2, 3, 5), { caches = local_caches })
        end)
        local cached_local = sm.concat({ first_chunk, second_chunk }, 2)
        assert((cached_local - local_full):abs():max():get() <= positional_tolerance,
            "sliding-window local cached chunks differ from full forward")
    end
    do
        local bf_config = {}
        for key, value in pairs(config) do bf_config[key] = value end
        bf_config.dtype = "bfloat16"
        local normalized_bf = gpt_neo.config_from_hf({
            model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 2,
            max_position_embeddings = 8, activation_function = "gelu_new",
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0, torch_dtype = "bfloat16",
        })
        assert(normalized_bf.dtype == "bfloat16")
        local bf_model = gpt_neo.new(bf_config, device)
        assert(bf_model.wte.weight:dtype() == "bfloat16")
        assert(bf_model._blocks[1].attention.q_proj.weight:dtype() == "bfloat16")
        gpt_neo.load_hf_weights(bf_model, tensors)
        local bf_logits = sm.no_grad(function() return bf_model(ids) end)
        assert(bf_logits:isfinite():all():get())
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        gpt_neo.save_pretrained(bf_model, directory)
        local loaded_bf = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        assert(loaded_bf.config.dtype == "bfloat16")
        assert(loaded_bf.wte.weight:dtype() == "bfloat16")
        assert((sm.no_grad(function() return loaded_bf(ids) end) - bf_logits):abs():max():get() <= tolerance)
        local override = gpt_neo.from_pretrained(directory, { device = device, context = 6, dtype = "float32" })
        assert(override.config.dtype == "float32" and override.wte.weight:dtype() == "float32")
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("GPT-Neo dtype", function()
            local bad = {}
            for key, value in pairs(bf_config) do bad[key] = value end
            bad.dtype = "float16"
            gpt_neo.new(bad, device)
        end)
    end
    do
        local hf_config = {
            model_type = "gpt_neo", vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 2,
            max_position_embeddings = 8, activation_function = "gelu_new",
            attention_dropout = 0, resid_dropout = 0, embed_dropout = 0,
            bos_token_id = 1, eos_token_id = 2, pad_token_id = 0,
            architectures = { "GPTNeoForCausalLM" }, initializer_range = 0.03,
        }
        local normalized_ids = gpt_neo.config_from_hf(hf_config)
        assert(normalized_ids.bos_token_id == 1 and normalized_ids.eos_token_id == 2
            and normalized_ids.pad_token_id == 0 and normalized_ids.initializer_range == 0.03
            and normalized_ids.architectures[1] == "GPTNeoForCausalLM")
        local id_config = {}
        for key, value in pairs(config) do id_config[key] = value end
        id_config.bos_token_id, id_config.eos_token_id, id_config.pad_token_id = 1, 2, 0
        id_config.architectures, id_config.initializer_range = { "GPTNeoForCausalLM" }, 0.03
        local id_model = gpt_neo.new(id_config, device)
        assert(id_model.config.bos_token_id == 1 and id_model.config.pad_token_id == 0)
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        gpt_neo.save_pretrained(id_model, directory)
        check.fails("already exists", function() gpt_neo.save_pretrained(id_model, directory) end)
        gpt_neo.save_pretrained(id_model, directory, { overwrite = true })
        local restored_ids = gpt_neo.from_pretrained(directory, { device = device, context = 6 })
        assert(restored_ids.config.bos_token_id == 1 and restored_ids.config.eos_token_id == 2
            and restored_ids.config.pad_token_id == 0 and restored_ids.config.initializer_range == 0.03
            and restored_ids.config.architectures[1] == "GPTNeoForCausalLM")
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("eos_token_id must be a non-negative exact integer", function()
            local bad = {}
            for key, value in pairs(hf_config) do bad[key] = value end
            bad.eos_token_id = 1.5
            gpt_neo.config_from_hf(bad)
        end)
        check.fails("initializer_range must be positive", function()
            local bad = {}
            for key, value in pairs(hf_config) do bad[key] = value end
            bad.initializer_range = -1
            gpt_neo.config_from_hf(bad)
        end)
    end
    print("PASS " .. device .. " TinyStories GPT-Neo loader, unscaled attention, cached prefill/decode, and validation")
end
