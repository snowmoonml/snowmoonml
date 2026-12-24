-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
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
    check.fails("expected a gpt_neo HuggingFace config", function()
        gpt_neo.config_from_hf({ model_type = "gpt2" })
    end)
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
    print("PASS " .. device .. " TinyStories GPT-Neo loader, unscaled attention, cached prefill/decode, and validation")
end
