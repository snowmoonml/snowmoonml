-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local gpt2 = require("examples.gpt2.gpt2_model")
local files = require("snowmoon.core.checkpoint_file")
local check = require("tests.check")
local reference = require("tests.fixtures.gpt2_reference")

return function(device)
    local config = gpt2.config_from_hf(reference.config)
    config.context = 6
    local model = gpt2.new(config, device)
    local function values(shape, offset)
        local count = 1
        for _, extent in ipairs(shape) do count = count * extent end
        local data = {}
        for index = 1, count do data[index] = ((index * 7 + offset) % 19 - 9) / 40 end
        return sm.tensor(data, shape, { device = device, dtype = "float32" })
    end
    local keys = {
        { "transformer.wte.weight", { 7, 4 } },
        { "transformer.wpe.weight", { 8, 4 } },
    }
    for layer = 0, 1 do
        local prefix = "transformer.h." .. layer
        for _, entry in ipairs({
            { prefix .. ".ln_1.weight", { 4 } }, { prefix .. ".ln_1.bias", { 4 } },
            { prefix .. ".ln_2.weight", { 4 } }, { prefix .. ".ln_2.bias", { 4 } },
            { prefix .. ".attn.c_attn.weight", { 4, 12 } },
            { prefix .. ".attn.c_attn.bias", { 12 } },
            { prefix .. ".attn.c_proj.weight", { 4, 4 } },
            { prefix .. ".attn.c_proj.bias", { 4 } },
            { prefix .. ".mlp.c_fc.weight", { 4, 8 } }, { prefix .. ".mlp.c_fc.bias", { 8 } },
            { prefix .. ".mlp.c_proj.weight", { 8, 4 } }, { prefix .. ".mlp.c_proj.bias", { 4 } },
        }) do keys[#keys + 1] = entry end
    end
    keys[#keys + 1] = { "transformer.ln_f.weight", { 4 } }
    keys[#keys + 1] = { "transformer.ln_f.bias", { 4 } }
    keys[#keys + 1] = { "lm_head.weight", { 7, 4 } }
    local tensors, offset = {}, 1
    for _, entry in ipairs(keys) do
        tensors[entry[1]] = values(entry[2], offset)
        offset = offset + 3
    end
    gpt2.load_hf_weights(model, tensors)
    local ids = sm.indices(reference.ids, { 1, 5 }, { device = device })
    local logits = sm.no_grad(function() return model(ids) end)
    local expected = sm.tensor(reference.expected_logits.values, reference.expected_logits.shape,
        { device = device })
    check.tensor(logits, { 1, 5, 7 }, expected:to_table({ flat = true }), 5e-5)
    assert((logits - expected):abs():max():get() <= 5e-5, "GPT-2 reference logits mismatch")

    -- Explicit default position_ids and invalid position metadata.
    local explicit_positions = sm.indices({ 1, 2, 3, 4, 5 }, { 1, 5 }, { device = device })
    local explicit = sm.no_grad(function()
        return model(ids, { position_ids = explicit_positions })
    end)
    assert((explicit - logits):abs():max():get() <= 1e-6)
    check.fails("position_ids must be an integer tensor", function()
        model(ids, { position_ids = sm.tensor({ 1, 2, 3, 4, 5 }, { 1, 5 }, { device = device }) })
    end)
    check.fails("position_ids expects [batch, time]", function()
        model(ids, { position_ids = sm.indices({ 1, 2, 3, 4, 5 }, { 5 }, { device = device }) })
    end)

    local function caches(batch)
        local result = {}
        for index = 1, 2 do
            result[index] = sm.nn.KVCache({ batch = batch, heads = 2, capacity = 6,
                key_depth = 2, value_depth = 2, device = device })
        end
        return result
    end
    local active = caches(1)
    local chunk_one = sm.no_grad(function()
        return model(ids:slice(2, 1, 2), { caches = active })
    end)
    local chunk_two = sm.no_grad(function()
        return model(ids:slice(2, 3, 4), { caches = active })
    end)
    local chunk_three = sm.no_grad(function()
        return model(ids:slice(2, 5, 5), { caches = active })
    end)
    local tolerance = device == "cuda" and 1e-4 or 1e-5
    local cached = sm.concat({ chunk_one, chunk_two, chunk_three }, 2)
    assert((cached - logits):abs():max():get() <= tolerance, "GPT-2 cached chunks differ from full forward")
    active[1]:reset()
    active[2]:reset()
    local reset = sm.no_grad(function() return model(ids:slice(2, 1, 2), { caches = active }) end)
    assert((reset - logits:slice(2, 1, 2)):abs():max():get() <= tolerance)

    do
        local batch_ids = sm.indices({ 1, 2, 3, 4, 5, 2, 3, 7, 7, 7 }, { 2, 5 }, { device = device })
        local padding = sm.tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1 }, { 2, 5 },
            { device = device, dtype = "float32" })
        local padded = sm.no_grad(function() return model(batch_ids, { padding_mask = padding }) end)
        local row_one = sm.no_grad(function() return model(batch_ids:slice(1, 1, 1)) end)
        local row_two = sm.no_grad(function() return model(batch_ids:slice(1, 2, 2):slice(2, 1, 3)) end)
        assert((padded:select(1, 1) - row_one:select(1, 1)):abs():max():get() <= tolerance)
        assert((padded:select(1, 2):slice(1, 1, 3) - row_two:select(1, 1)):abs():max():get() <= tolerance)
        local batch_caches, chunks = caches(2), {}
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
        assert((cached_padded - padded):abs():max():get() <= tolerance)
        check.fails("padding_mask must be an FP32 tensor", function()
            model(batch_ids:slice(2, 1, 1), { padding_mask = sm.tensor({ 0, 0 }, { 2, 1 },
                { device = device, dtype = "int32" }) })
        end)
        check.fails("padding_mask expects [batch, total_length]", function()
            model(batch_ids:slice(2, 1, 1), { padding_mask = padding })
        end)
    end

    do
        local exported = gpt2.hf_tensors(model)
        assert(exported["lm_head.weight"] ~= nil and exported["transformer.h.0.attn.c_attn.weight"] ~= nil)
        assert(table.concat(exported["transformer.h.0.attn.c_attn.weight"]:shape(), "x") == "4x12")
        local roundtrip = gpt2.new(config, device)
        gpt2.load_hf_weights(roundtrip, exported)
        local roundtrip_logits = sm.no_grad(function() return roundtrip(ids) end)
        assert((roundtrip_logits - logits):abs():max():get() <= tolerance)

        local tied_config = {}
        for key, value in pairs(config) do tied_config[key] = value end
        tied_config.tie_word_embeddings = true
        local tied = gpt2.new(tied_config, device)
        local tied_tensors = {}
        for key, value in pairs(tensors) do if key ~= "lm_head.weight" then tied_tensors[key] = value end end
        gpt2.load_hf_weights(tied, tied_tensors)
        assert(tied.lm_head.weight == tied.wte.weight)
        local tied_map = gpt2.hf_tensors(tied)
        assert(tied_map["lm_head.weight"] == nil and tied_map["transformer.wte.weight"] ~= nil)
        local tied_reloaded = gpt2.new(tied_config, device)
        gpt2.load_hf_weights(tied_reloaded, tied_map)
        assert((sm.no_grad(function() return tied_reloaded(ids) end)
            - sm.no_grad(function() return tied(ids) end)):abs():max():get() <= tolerance)
        local missing = {}
        for key, value in pairs(tied_map) do if key ~= "transformer.wte.weight" then missing[key] = value end end
        check.fails("missing HF GPT-2 tensor: transformer.wte.weight", function()
            gpt2.load_hf_weights(gpt2.new(tied_config, device), missing)
        end)
        local extra = {}
        for key, value in pairs(exported) do extra[key] = value end
        extra.extra = values({ 1 }, 1)
        check.fails("unexpected HF GPT-2 tensor: extra", function()
            gpt2.load_hf_weights(gpt2.new(config, device), extra)
        end)
        local wrong = {}
        for key, value in pairs(exported) do wrong[key] = value end
        wrong["transformer.ln_f.bias"] = values({ 3 }, 1)
        check.fails("shape mismatch", function()
            gpt2.load_hf_weights(gpt2.new(config, device), wrong)
        end)
    end

    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        local written = gpt2.save_pretrained(model, directory)
        assert(written == directory .. "/model.safetensors")
        local loaded = gpt2.from_pretrained(directory, { device = device, context = 6 })
        assert(loaded.config.context == 6 and not loaded.config.tie_word_embeddings)
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        assert((loaded_logits - logits):abs():max():get() <= tolerance)
        local index = gpt2.save_pretrained(model, directory, { max_shard_size = 512, overwrite = true })
        assert(not files.exists(written))
        local sharded = gpt2.from_pretrained(directory, { device = device })
        assert((sm.no_grad(function() return sharded(ids) end) - logits):abs():max():get() <= tolerance)
        gpt2.save_pretrained(model, directory, { overwrite = true })
        assert(files.exists(written) and not files.exists(index))
        check.fails("unknown GPT-2 from_pretrained option", function()
            gpt2.from_pretrained(directory, { extra = true })
        end)
        check.fails("cannot read GPT-2 weights", function()
            gpt2.from_pretrained(directory, { device = device, weights = "missing.safetensors" })
        end)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end

    do
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        gpt2.save_pretrained(model, directory)
        local function read(path)
            local file = assert(io.open(path, "rb"))
            local content = file:read("*a")
            file:close()
            return content
        end
        local config_before = read(directory .. "/config.json")
        local weight_before = read(directory .. "/model.safetensors")
        check.fails("already exists", function() gpt2.save_pretrained(model, directory) end)
        assert(read(directory .. "/config.json") == config_before
            and read(directory .. "/model.safetensors") == weight_before,
            "failed save_pretrained changed an existing valid model directory")
        assert(os.remove(directory .. "/model.safetensors"))
        check.fails("already exists", function() gpt2.save_pretrained(model, directory) end)
        local probe = io.open(directory .. "/model.safetensors", "rb")
        assert(probe == nil, "failed save_pretrained published weights before config conflict")
        assert(read(directory .. "/config.json") == config_before)
        assert(os.execute("rm -rf '" .. directory .. "'"))

        local blocked = os.tmpname()
        os.remove(blocked)
        assert(os.execute("mkdir -p '" .. blocked .. "/config.json'"))
        check.fails("output path is a directory", function()
            gpt2.save_pretrained(model, blocked, { overwrite = true })
        end)
        local weights_probe = io.open(blocked .. "/model.safetensors", "rb")
        assert(weights_probe == nil, "config directory failure published weights")
        assert(os.execute("rm -rf '" .. blocked .. "'"))

        local weights_blocked = os.tmpname()
        os.remove(weights_blocked)
        assert(os.execute("mkdir -p '" .. weights_blocked .. "/model.safetensors'"))
        check.fails("output path is a directory", function()
            gpt2.save_pretrained(model, weights_blocked, { overwrite = true })
        end)
        local config_probe = io.open(weights_blocked .. "/config.json", "rb")
        assert(config_probe == nil, "weights directory failure published config")
        assert(os.execute("rm -rf '" .. weights_blocked .. "'"))

        local shard_blocked = os.tmpname()
        os.remove(shard_blocked)
        local old_name = shard_blocked .. "/model-00001-of-00001.safetensors"
        assert(os.execute("mkdir -p '" .. old_name .. "'"))
        check.fails("already exists", function()
            gpt2.save_pretrained(model, shard_blocked, { max_shard_size = 1048576 })
        end)
        assert(not files.exists(shard_blocked .. "/config.json"))
        gpt2.save_pretrained(model, shard_blocked, { max_shard_size = 1048576, overwrite = true })
        assert(files.is_directory(old_name))
        local reloaded = gpt2.from_pretrained(shard_blocked, { device = device })
        assert((sm.no_grad(function() return reloaded(ids) end) - logits):abs():max():get() <= tolerance)
        check.fails("weights and config must have distinct paths", function()
            gpt2.save_pretrained(model, shard_blocked, { weights = "./config.json", overwrite = true })
        end)
        assert(os.execute("rm -rf '" .. shard_blocked .. "'"))
    end

    do
        for _, activation in ipairs({ "gelu_new", "gelu", "gelu_pytorch_tanh", "relu", "silu", "tanh" }) do
            local cfg = {}
            for key, value in pairs(reference.config) do cfg[key] = value end
            cfg.activation_function = activation
            local normalized = gpt2.config_from_hf(cfg)
            local variant = gpt2.new(normalized, device)
            gpt2.load_hf_weights(variant, tensors)
            local variant_logits = sm.no_grad(function() return variant(ids) end)
            assert(variant_logits:isfinite():all():get(), "GPT-2 activation variant produced non-finite logits")
        end
        local scaled = {}
        for key, value in pairs(reference.config) do scaled[key] = value end
        scaled.scale_attn_weights = false
        scaled.scale_attn_by_inverse_layer_idx = true
        local scaled_model = gpt2.new(gpt2.config_from_hf(scaled), device)
        gpt2.load_hf_weights(scaled_model, tensors)
        assert(sm.no_grad(function() return scaled_model(ids) end):isfinite():all():get())
        check.fails("expected a gpt2 HuggingFace config", function()
            gpt2.config_from_hf({ model_type = "gpt_neo" })
        end)
        check.fails("GPT-2 n_embd must divide by n_head", function()
            local bad = {}
            for key, value in pairs(reference.config) do bad[key] = value end
            bad.n_embd = 5
            gpt2.config_from_hf(bad)
        end)
        check.fails("GPT-2 intermediate_size must be a positive exact integer", function()
            gpt2.new({ vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
                max_positions = 8, intermediate_size = 0 }, device)
        end)
        check.fails("unknown GPT-2 option", function()
            gpt2.new({ vocab_size = 7, hidden_size = 4, num_heads = 2, num_layers = 1,
                max_positions = 8, extra = true }, device)
        end)
    end
    do
        local compiled = sm.jit(model)
        local compiled_logits = compiled(ids)
        assert((compiled_logits - logits):abs():max():get() <= tolerance,
            "compiled GPT-2 differs from eager forward")
    end
    print("PASS " .. device .. " GPT-2 HF mapping, reference logits, cache/padding, tied weights, JIT, and pretrained roundtrip")
end
