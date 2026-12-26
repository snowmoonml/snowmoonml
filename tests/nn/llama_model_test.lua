-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local check = require("tests.check")

return function(device)
    local config = {
        model_type = "llama", vocab_size = 7, hidden_size = 4, num_attention_heads = 2,
        num_key_value_heads = 1, intermediate_size = 8, num_hidden_layers = 2,
        max_position_embeddings = 6, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = false,
    }
    local normalized = llama.config_from_hf(config)
    local model = llama.new(normalized, device)
    local tensors = {}
    local offset = 0
    local function values(shape)
        local count = 1
        for _, extent in ipairs(shape) do count = count * extent end
        local data = {}
        for index = 1, count do
            data[index] = ((index * 7 + offset) % 19 - 9) / 40
        end
        offset = offset + 3
        return sm.tensor(data, shape, { device = device, dtype = "float32" })
    end
    local function put(key, shape) tensors[key] = values(shape) end
    put("model.embed_tokens.weight", { 7, 4 })
    for index = 0, 1 do
        local prefix = "model.layers." .. index
        put(prefix .. ".input_layernorm.weight", { 4 })
        put(prefix .. ".self_attn.q_proj.weight", { 4, 4 })
        put(prefix .. ".self_attn.k_proj.weight", { 2, 4 })
        put(prefix .. ".self_attn.v_proj.weight", { 2, 4 })
        put(prefix .. ".self_attn.o_proj.weight", { 4, 4 })
        put(prefix .. ".post_attention_layernorm.weight", { 4 })
        put(prefix .. ".mlp.gate_proj.weight", { 8, 4 })
        put(prefix .. ".mlp.up_proj.weight", { 8, 4 })
        put(prefix .. ".mlp.down_proj.weight", { 4, 8 })
    end
    put("model.norm.weight", { 4 })
    put("lm_head.weight", { 7, 4 })
    llama.load_hf_weights(model, tensors)
    local ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
    local logits = sm.no_grad(function() return model(ids) end)
    assert(logits:shape()[1] == 1 and logits:shape()[2] == 4 and logits:shape()[3] == 7)
    assert(logits:isfinite():all():get())
    local compiled = sm.jit(model)
    local compiled_logits = compiled(ids)
    assert((compiled_logits - logits):abs():max():get() <= (device == "cuda" and 2e-4 or 1e-5),
        "compiled Llama logits differ from eager")

    local caches = {}
    for layer = 1, 2 do
        caches[layer] = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 2,
            value_depth = 2, capacity = 6, device = device })
    end
    local first = sm.no_grad(function()
        return model(ids:slice(2, 1, 2), { caches = caches })
    end)
    local second = sm.no_grad(function()
        return model(ids:slice(2, 3, 4), { caches = caches })
    end)
    local combined = sm.concat({ first, second }, 2)
    local tolerance = device == "cuda" and 1e-4 or 1e-5
    assert((combined - logits):abs():max():get() <= tolerance)

    check.fails("expected a llama HuggingFace config", function()
        llama.config_from_hf({ model_type = "gpt2" })
    end)
    check.fails("missing HF Llama tensor", function()
        local missing = {}
        for key, value in pairs(tensors) do if key ~= "model.norm.weight" then missing[key] = value end end
        llama.load_hf_weights(llama.new(normalized, device), missing)
    end)
    check.fails("unexpected HF Llama tensor", function()
        local extra = {}
        for key, value in pairs(tensors) do extra[key] = value end
        extra.extra = values({ 1 })
        llama.load_hf_weights(llama.new(normalized, device), extra)
    end)
    do
        local wrong = {}
        for key, value in pairs(tensors) do wrong[key] = value end
        wrong["model.norm.weight"] = values({ 3 })
        check.fails("shape mismatch", function()
            llama.load_hf_weights(llama.new(normalized, device), wrong)
        end)
    end

    local tied_config = {}
    for key, value in pairs(config) do tied_config[key] = value end
    tied_config.tie_word_embeddings = true
    local tied_model = llama.new(llama.config_from_hf(tied_config), device)
    assert(tied_model.head.weight == tied_model.embed.weight)
    local tied_tensors = {}
    for key, value in pairs(tensors) do
        if key ~= "lm_head.weight" then tied_tensors[key] = value end
    end
    llama.load_hf_weights(tied_model, tied_tensors)
    assert(sm.no_grad(function() return tied_model(ids) end):isfinite():all():get())
    do
        local reloaded = llama.new(normalized, device)
        llama.load_hf_weights(reloaded, llama.hf_tensors(model))
        local reloaded_logits = sm.no_grad(function() return reloaded(ids) end)
        assert((reloaded_logits - logits):abs():max():get() <= tolerance)
        local tied_reloaded = llama.new(llama.config_from_hf(tied_config), device)
        local tied_map = llama.hf_tensors(tied_model)
        assert(tied_map["lm_head.weight"] == nil)
        llama.load_hf_weights(tied_reloaded, tied_map)
        assert((sm.no_grad(function() return tied_reloaded(ids) end)
            - sm.no_grad(function() return tied_model(ids) end)):abs():max():get() <= tolerance)
    end

    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        local cpu = {}
        for key, value in pairs(tensors) do cpu[key] = value:to("cpu") end
        sm.checkpoint.write_tensors(directory .. "/model.safetensors", cpu)
        local file = assert(io.open(directory .. "/config.json", "wb"))
        file:write([[{"model_type":"llama","vocab_size":7,"hidden_size":4,"num_attention_heads":2,]] ..
            [["num_key_value_heads":1,"intermediate_size":8,"num_hidden_layers":2,]] ..
            [["max_position_embeddings":6,"rms_norm_eps":0.00001,"rope_theta":10000,]] ..
            [["tie_word_embeddings":false}]])
        file:close()
        local loaded = llama.from_pretrained(directory, { device = device })
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        assert((loaded_logits - logits):abs():max():get() <= tolerance)
        assert(os.remove(directory .. "/model.safetensors"))
        sm.checkpoint.write_tensors(directory .. "/model.safetensors.index.json", cpu, { max_shard_size = 256 })
        local sharded = llama.from_pretrained(directory, { device = device })
        assert((sm.no_grad(function() return sharded(ids) end) - logits):abs():max():get() <= tolerance)
        check.fails("unknown Llama from_pretrained option", function()
            llama.from_pretrained(directory, { extra = true })
        end)
        check.fails("cannot read Llama weights", function()
            llama.from_pretrained(directory, { device = device, weights = "missing.safetensors" })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(model, directory)
        local loaded = llama.from_pretrained(directory, { device = device })
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        assert((loaded_logits - logits):abs():max():get() <= tolerance)
        assert(os.remove(directory .. "/model.safetensors"))
        llama.save_pretrained(model, directory, { max_shard_size = 256, overwrite = true })
        local sharded = llama.from_pretrained(directory, { device = device })
        assert((sm.no_grad(function() return sharded(ids) end) - logits):abs():max():get() <= tolerance)
        assert(os.remove(directory .. "/model.safetensors.index.json"))
        assert(os.remove(directory .. "/config.json"))
        for _, file in ipairs({ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
            "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors" }) do
            os.remove(directory .. "/" .. file)
        end
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    do
        local bias_config = {}
        for key, value in pairs(config) do bias_config[key] = value end
        bias_config.attention_bias = true
        bias_config.mlp_bias = true
        local normalized_bias = llama.config_from_hf(bias_config)
        assert(normalized_bias.attention_bias == true and normalized_bias.mlp_bias == true)
        local bias_model = llama.new(normalized_bias, device)
        local bias_tensors = {}
        for key, value in pairs(tensors) do bias_tensors[key] = value end
        offset = 0
        for index = 0, 1 do
            local prefix = "model.layers." .. index
            bias_tensors[prefix .. ".self_attn.q_proj.bias"] = values({ 4 })
            bias_tensors[prefix .. ".self_attn.k_proj.bias"] = values({ 2 })
            bias_tensors[prefix .. ".self_attn.v_proj.bias"] = values({ 2 })
            bias_tensors[prefix .. ".self_attn.o_proj.bias"] = values({ 4 })
            bias_tensors[prefix .. ".mlp.gate_proj.bias"] = values({ 8 })
            bias_tensors[prefix .. ".mlp.up_proj.bias"] = values({ 8 })
            bias_tensors[prefix .. ".mlp.down_proj.bias"] = values({ 4 })
        end
        llama.load_hf_weights(bias_model, bias_tensors)
        local bias_logits = sm.no_grad(function() return bias_model(ids) end)
        assert(bias_logits:isfinite():all():get())
        local exported = llama.hf_tensors(bias_model)
        assert(exported["model.layers.0.self_attn.q_proj.bias"] ~= nil)
        assert(exported["model.layers.1.mlp.down_proj.bias"] ~= nil)
        local bias_reloaded = llama.new(normalized_bias, device)
        llama.load_hf_weights(bias_reloaded, exported)
        assert((sm.no_grad(function() return bias_reloaded(ids) end) - bias_logits):abs():max():get() <= tolerance)
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(bias_model, directory)
        local bias_loaded = llama.from_pretrained(directory, { device = device })
        assert((sm.no_grad(function() return bias_loaded(ids) end) - bias_logits):abs():max():get() <= tolerance)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    check.fails("attention_bias must be a boolean", function()
        local bad = {}
        for key, value in pairs(config) do bad[key] = value end
        bad.attention_bias = "yes"
        llama.config_from_hf(bad)
    end)
    do
        local scaled_config = {}
        for key, value in pairs(config) do scaled_config[key] = value end
        scaled_config.rope_scaling = { type = "linear", factor = 2 }
        local normalized_scaled = llama.config_from_hf(scaled_config)
        assert(normalized_scaled.rope_scaling_factor == 2)
        local scaled_model = llama.new(normalized_scaled, device)
        llama.load_hf_weights(scaled_model, tensors)
        local scaled_logits = sm.no_grad(function() return scaled_model(ids) end)
        assert(scaled_logits:isfinite():all():get())
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(scaled_model, directory)
        local reloaded = llama.from_pretrained(directory, { device = device })
        assert(reloaded.config.rope_scaling_factor == 2)
        assert((sm.no_grad(function() return reloaded(ids) end) - scaled_logits):abs():max():get() <= tolerance)
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("rope_scaling type is unsupported", function()
            local bad = {}
            for key, value in pairs(config) do bad[key] = value end
            bad.rope_scaling = { type = "dynamic", factor = 2 }
            llama.config_from_hf(bad)
        end)
        check.fails("rope_scaling factor must be finite", function()
            local bad = {}
            for key, value in pairs(config) do bad[key] = value end
            bad.rope_scaling = { type = "linear", factor = 0.5 }
            llama.config_from_hf(bad)
        end)
    end
    do
        local bf_config = {}
        for key, value in pairs(config) do bf_config[key] = value end
        bf_config.dtype = "bfloat16"
        local normalized_bf = llama.config_from_hf(bf_config)
        assert(normalized_bf.dtype == "bfloat16")
        local bf_model = llama.new(normalized_bf, device)
        assert(bf_model.embed.weight:dtype() == "bfloat16")
        assert(bf_model.layers[1].q_proj.weight:dtype() == "bfloat16")
        assert(bf_model.norm.weight:dtype() == "bfloat16")
        llama.load_hf_weights(bf_model, tensors)
        local bf_logits = sm.no_grad(function() return bf_model(ids) end)
        assert(bf_logits:isfinite():all():get())
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(bf_model, directory)
        local loaded_bf = llama.from_pretrained(directory, { device = device })
        assert(loaded_bf.config.dtype == "bfloat16")
        assert(loaded_bf.embed.weight:dtype() == "bfloat16")
        local loaded_logits = sm.no_grad(function() return loaded_bf(ids) end):cast("float32")
        assert((loaded_logits - bf_logits:cast("float32")):abs():max():get() <= tolerance)
        local override = llama.from_pretrained(directory, { device = device, dtype = "float32" })
        assert(override.config.dtype == "float32" and override.embed.weight:dtype() == "float32")
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("Llama dtype", function()
            local bad = {}
            for key, value in pairs(config) do bad[key] = value end
            bad.dtype = "float16"
            llama.config_from_hf(bad)
        end)
    end
    do
        local id_config = {}
        for key, value in pairs(config) do id_config[key] = value end
        id_config.bos_token_id, id_config.eos_token_id, id_config.pad_token_id = 1, 2, 0
        id_config.architectures = { "LlamaForCausalLM" }
        id_config.initializer_range = 0.03
        local normalized_ids = llama.config_from_hf(id_config)
        assert(normalized_ids.bos_token_id == 1 and normalized_ids.eos_token_id == 2
            and normalized_ids.pad_token_id == 0 and normalized_ids.initializer_range == 0.03
            and normalized_ids.architectures[1] == "LlamaForCausalLM")
        local id_model = llama.new(normalized_ids, device)
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(id_model, directory)
        check.fails("already exists", function() llama.save_pretrained(id_model, directory) end)
        llama.save_pretrained(id_model, directory, { overwrite = true })
        local restored_ids = llama.from_pretrained(directory, { device = device })
        assert(restored_ids.config.bos_token_id == 1 and restored_ids.config.eos_token_id == 2
            and restored_ids.config.pad_token_id == 0 and restored_ids.config.initializer_range == 0.03
            and restored_ids.config.architectures[1] == "LlamaForCausalLM")
        assert(os.execute("rm -rf '" .. directory .. "'"))
        check.fails("bos_token_id must be a non-negative exact integer", function()
            local bad = {}
            for key, value in pairs(config) do bad[key] = value end
            bad.bos_token_id = -1
            llama.config_from_hf(bad)
        end)
        check.fails("initializer_range must be positive", function()
            local bad = {}
            for key, value in pairs(config) do bad[key] = value end
            bad.initializer_range = 0
            llama.config_from_hf(bad)
        end)
    end
    print("PASS " .. device .. " Llama config/state mapping, tied embeddings, caches, and from_pretrained")
end
