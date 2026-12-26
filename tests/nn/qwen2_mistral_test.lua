-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local check = require("tests.check")
local fixture = require("tests.fixtures.qwen2_mistral_reference")

return function(device)
    local function tensor(entry)
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    for _, kind in ipairs({ "qwen2", "mistral" }) do
        local data = fixture[kind]
        local raw = sm.json.decode(data.config)
        local config = llama.config_from_hf(raw)
        assert(config.model_type == kind)
        local bias = config.projection_bias
        assert(bias.q == (kind == "qwen2") and bias.k == (kind == "qwen2")
            and bias.v == (kind == "qwen2") and bias.o == false)
        local model = llama.new(config, device)
        local tensors = {}
        for name, entry in pairs(data.tensors) do tensors[name] = tensor(entry) end
        llama.load_hf_weights(model, tensors)
        local ids = sm.indices(data.inputs.ids, { 1, 4 }, { device = device })
        local logits = sm.no_grad(function() return model(ids) end)
        local tolerance = device == "cuda" and 1e-9 or 1e-10
        check.tensor(logits, data.expected.shape, data.expected.values, tolerance)
        local compiled = sm.jit(model)
        local compiled_logits = compiled(ids)
        check.tensor(compiled_logits, data.expected.shape, data.expected.values, tolerance)

        local caches = {}
        for layer = 1, config.num_hidden_layers do
            caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_key_value_heads,
                key_depth = config.head_dim, value_depth = config.head_dim,
                capacity = config.context, device = device, dtype = config.dtype })
        end
        local first_ids = sm.indices({ data.inputs.ids[1], data.inputs.ids[2] }, { 1, 2 }, { device = device })
        local second_ids = sm.indices({ data.inputs.ids[3], data.inputs.ids[4] }, { 1, 2 }, { device = device })
        local first_logits = sm.no_grad(function() return model(first_ids, { caches = caches }) end)
        local second_logits = sm.no_grad(function() return model(second_ids, { caches = caches }) end)
        local combined = sm.concat({ first_logits, second_logits }, 2)
        check.tensor(combined, data.expected.shape, data.expected.values, tolerance)

        local exported = llama.hf_tensors(model)
        local prefix = "model.layers.0.self_attn."
        if kind == "qwen2" then
            assert(exported[prefix .. "q_proj.bias"] and exported[prefix .. "k_proj.bias"]
                and exported[prefix .. "v_proj.bias"])
            assert(exported[prefix .. "o_proj.bias"] == nil)
        else
            assert(exported[prefix .. "q_proj.bias"] == nil
                and exported[prefix .. "k_proj.bias"] == nil
                and exported[prefix .. "v_proj.bias"] == nil
                and exported[prefix .. "o_proj.bias"] == nil
                and config.sliding_window == 4)
        end
        local fresh = llama.new(llama.config_from_hf(raw), device)
        llama.load_hf_weights(fresh, exported)
        check.tensor(sm.no_grad(function() return fresh(ids) end),
            data.expected.shape, data.expected.values, tolerance)

        local broken = {}
        for key, value in pairs(tensors) do broken[key] = value end
        if kind == "qwen2" then
            broken[prefix .. "q_proj.bias"] = nil
            check.fails("missing HF Llama tensor", function()
                llama.load_hf_weights(llama.new(config, device), broken)
            end)
            broken = {}
            for key, value in pairs(tensors) do broken[key] = value end
            broken[prefix .. "o_proj.bias"] = tensor({ shape = { 4 }, values = { 0, 0, 0, 0 } })
            check.fails("unexpected HF Llama tensor", function()
                llama.load_hf_weights(llama.new(config, device), broken)
            end)
        else
            broken[prefix .. "q_proj.bias"] = tensor({ shape = { 4 }, values = { 0, 0, 0, 0 } })
            check.fails("unexpected HF Llama tensor", function()
                llama.load_hf_weights(llama.new(config, device), broken)
            end)
        end

        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(model, directory, { overwrite = true })
        local saved = assert(io.open(directory .. "/config.json", "rb"))
        local saved_config = sm.json.decode(saved:read("*a"))
        saved:close()
        assert(saved_config.model_type == kind)
        if kind == "mistral" then assert(saved_config.sliding_window == 4) end
        local loaded = llama.from_pretrained(directory, { device = device })
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        check.tensor(loaded_logits, data.expected.shape, data.expected.values, tolerance)
        assert(os.execute("rm -rf '" .. directory .. "'"))
    end
    check.fails("Qwen2 sliding-window attention is unavailable", function()
        local raw = sm.json.decode(fixture.qwen2.config)
        raw.use_sliding_window = true
        llama.config_from_hf(raw)
    end)
    check.fails("Mistral mlp_bias must be false", function()
        local raw = sm.json.decode(fixture.mistral.config)
        raw.mlp_bias = true
        llama.config_from_hf(raw)
    end)
    print("PASS " .. device .. " Qwen2/Mistral config, projection-bias mapping, NumPy logits, compiled forwards, and HF roundtrip")
end
