-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local llama = require("examples.llama.llama_model")
local json = require("snowmoon.core.json")

return function(device)
    local tolerance = device == "cuda" and 2e-4 or 2e-5
    local function config(overrides)
        local value = {
            model_type = "llama", vocab_size = 16, hidden_size = 16, num_attention_heads = 2,
            num_key_value_heads = 1, head_dim = 8, intermediate_size = 16, num_hidden_layers = 2,
            max_position_embeddings = 8, rms_norm_eps = 1e-5, rope_theta = 10000,
            tie_word_embeddings = true,
        }
        for key, item in pairs(overrides or {}) do value[key] = item end
        return value
    end
    local function close(left, right, limit, message)
        local error = (left - right):abs():max():get()
        assert(error <= (limit or tolerance), (message or "mismatch") .. ": " .. error)
    end
    local function tokens(values, shape)
        return sm.indices(values, shape, { device = device, dtype = "int64" })
    end

    do
        local normalized = llama.config_from_hf(config())
        assert(normalized.partial_rotary_factor == 1 and normalized.rope_scaling == nil)
        assert(normalized.rope_scaling_factor == 1)
        assert(normalized.no_rope_layers[1] == 1 and normalized.no_rope_layers[2] == 1)
        assert(normalized.no_rope_layer_interval == 4)

        local abf = llama.config_from_hf(config({ rope_theta = 5000000 }))
        assert(abf.rope_theta == 5000000 and abf.rope_scaling == nil)

        local yarn = llama.config_from_hf(config({
            rope_scaling = { type = "yarn", factor = 4, original_max_position_embeddings = 4,
                beta_fast = 16, beta_slow = 2, truncate = false, attention_factor = 1.25 },
            partial_rotary_factor = 0.5, no_rope_layers = { 1, 0 }, no_rope_layer_interval = 2,
        }))
        assert(yarn.rope_scaling.type == "yarn" and yarn.rope_scaling.factor == 4)
        assert(yarn.rope_scaling.original_max_position_embeddings == 4)
        assert(yarn.rope_scaling.attention_factor == 1.25 and yarn.rope_scaling.beta_fast == 16
            and yarn.rope_scaling.beta_slow == 2 and yarn.rope_scaling.truncate == false)
        assert(yarn.partial_rotary_factor == 0.5 and yarn.rope_scaling_factor == 1)
        assert(yarn.no_rope_layers[1] == 1 and yarn.no_rope_layers[2] == 0
            and yarn.no_rope_layer_interval == 2)

        local fallback = llama.config_from_hf(config({ rope_scaling = { rope_type = "yarn", factor = 2 } }))
        assert(fallback.rope_scaling.type == "yarn"
            and fallback.rope_scaling.original_max_position_embeddings == 8)
        assert(math.abs(fallback.rope_scaling.attention_factor - (1 + 0.1 * math.log(2))) < 1e-12)
        assert(fallback.rope_scaling.beta_fast == 32 and fallback.rope_scaling.beta_slow == 1
            and fallback.rope_scaling.truncate == true)

        local mscale = llama.config_from_hf(config({
            rope_scaling = { type = "yarn", factor = 4, mscale = 1.2, mscale_all_dim = 0.8 },
        }))
        local expected_mscale = (1 + 0.1 * 1.2 * math.log(4)) / (1 + 0.1 * 0.8 * math.log(4))
        assert(math.abs(mscale.rope_scaling.attention_factor - expected_mscale) < 1e-12)

        local interval = llama.config_from_hf(config({
            num_hidden_layers = 4, no_rope_layer_interval = 4,
        }))
        assert(interval.no_rope_layers[1] == 1 and interval.no_rope_layers[2] == 1
            and interval.no_rope_layers[3] == 1 and interval.no_rope_layers[4] == 0)

        check.fails("type and rope_type must match", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", rope_type = "linear", factor = 2 } }))
        end)
        check.fails("type is unsupported", function()
            llama.config_from_hf(config({ rope_scaling = { type = "dynamic", factor = 2 } }))
        end)
        check.fails("unknown Llama rope_scaling field", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", factor = 2, typo = 1 } }))
        end)
        check.fails("factor must be finite and at least 1", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", factor = 0.5 } }))
        end)
        check.fails("beta_fast must be at least beta_slow", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", factor = 2,
                beta_fast = 1, beta_slow = 2 } }))
        end)
        check.fails("attention_factor must be finite and greater than 0", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", factor = 2, attention_factor = 0 } }))
        end)
        check.fails("original_max_position_embeddings must be a positive exact integer", function()
            llama.config_from_hf(config({ rope_scaling = { type = "yarn", factor = 2,
                original_max_position_embeddings = 4.5 } }))
        end)
        check.fails("partial_rotary_factor must be finite in (0, 1]", function()
            llama.config_from_hf(config({ partial_rotary_factor = 0 }))
        end)
        check.fails("even integer rotary dimension", function()
            llama.config_from_hf(config({ partial_rotary_factor = 0.3 }))
        end)
        check.fails("positive even rotary dimension", function()
            llama.config_from_hf(config({ partial_rotary_factor = 0.125 }))
        end)
        check.fails("no_rope_layers must have one entry per layer", function()
            llama.config_from_hf(config({ no_rope_layers = { 1 } }))
        end)
        check.fails("no_rope_layers entries must be 0 or 1", function()
            llama.config_from_hf(config({ no_rope_layers = { 1, 2 } }))
        end)
        check.fails("no_rope_layer_interval must be a positive exact integer", function()
            llama.config_from_hf(config({ no_rope_layer_interval = 0 }))
        end)
        check.fails("no_rope_layers must be a dense array", function()
            llama.config_from_hf(config({ no_rope_layers = { [1] = 1, [3] = 0 } }))
        end)
    end

    do
        local normalized = llama.config_from_hf(config({
            max_position_embeddings = 12, rope_theta = 2000000,
            rope_scaling = { type = "yarn", factor = 3, original_max_position_embeddings = 4 },
            partial_rotary_factor = 0.5, no_rope_layers = { 1, 0 },
        }))
        local model = llama.new(normalized, device)
        assert(model.config.rope_scaling.type == "yarn" and model.config.rope_scaling.factor == 3)
        assert(model.config.partial_rotary_factor == 0.5 and model.config.no_rope_layers[2] == 0)
        local rotary_shape = model.rotary:shape()
        assert(rotary_shape[1] == 12 and rotary_shape[2] == 4)
        local expected_rotary = sm.nn.rope_tables(12, {
            dims = 4, base = 2000000, scaling = normalized.rope_scaling, device = device,
        })
        close(model.rotary, expected_rotary, 1e-6, "Llama rotary buffer")

        local ids = tokens({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        local logits = sm.no_grad(function() return model(ids) end)
        assert(logits:isfinite():all():get())
        local directory = os.tmpname()
        os.remove(directory)
        assert(os.execute("mkdir -p '" .. directory .. "'"))
        llama.save_pretrained(model, directory)
        local raw = json.decode(assert(io.open(directory .. "/config.json", "rb")):read("*a"))
        assert(raw.rope_theta == 2000000 and raw.partial_rotary_factor == 0.5)
        assert(raw.rope_scaling.type == "yarn" and raw.rope_scaling.factor == 3
            and raw.rope_scaling.original_max_position_embeddings == 4)
        assert(raw.no_rope_layers[1] == 1 and raw.no_rope_layers[2] == 0
            and raw.no_rope_layer_interval == 4)
        local loaded = llama.from_pretrained(directory, { device = device })
        local loaded_logits = sm.no_grad(function() return loaded(ids) end)
        close(logits, loaded_logits, tolerance, "yarn/partial/NoPE config reload logits")
        assert(loaded.config.rope_scaling.type == "yarn"
            and loaded.config.rope_scaling.attention_factor == normalized.rope_scaling.attention_factor)
        assert(loaded.config.partial_rotary_factor == 0.5
            and loaded.config.no_rope_layers[2] == 0 and loaded.rotary:shape()[2] == 4)
        assert(os.execute("rm -rf '" .. directory .. "'"))

        local linear = llama.new(llama.config_from_hf(config({ rope_scaling = { type = "linear", factor = 2 } })), device)
        local linear_dir = os.tmpname()
        os.remove(linear_dir)
        assert(os.execute("mkdir -p '" .. linear_dir .. "'"))
        llama.save_pretrained(linear, linear_dir)
        local linear_raw = json.decode(assert(io.open(linear_dir .. "/config.json", "rb")):read("*a"))
        assert(linear_raw.rope_scaling.type == "linear" and linear_raw.rope_scaling.factor == 2)
        assert(linear_raw.partial_rotary_factor == nil and linear_raw.no_rope_layers == nil)
        assert(os.execute("rm -rf '" .. linear_dir .. "'"))
    end

    do
        local ids = tokens({ 1, 2, 3, 4 }, { 1, 4 })
        local no_a = llama.new(llama.config_from_hf(config({
            rope_theta = 10000, no_rope_layers = { 0, 0 },
        })), device)
        local no_b = llama.new(llama.config_from_hf(config({
            rope_theta = 5000000, no_rope_layers = { 0, 0 },
        })), device)
        local logits_a = sm.no_grad(function() return no_a(ids) end)
        local logits_b = sm.no_grad(function() return no_b(ids) end)
        assert((logits_a - logits_b):abs():max():get() == 0,
            "all-NoPE model must ignore rope_theta")

        local rope_a = llama.new(llama.config_from_hf(config({
            rope_theta = 10000, no_rope_layers = { 1, 1 },
        })), device)
        local rope_b = llama.new(llama.config_from_hf(config({
            rope_theta = 5000000, no_rope_layers = { 1, 1 },
        })), device)
        local rope_logits_a = sm.no_grad(function() return rope_a(ids) end)
        local rope_logits_b = sm.no_grad(function() return rope_b(ids) end)
        assert((rope_logits_a - rope_logits_b):abs():max():get() > 1e-5,
            "all-RoPE model must observe rope_theta")

        local first = llama.new(llama.config_from_hf(config({ no_rope_layers = { 1, 0 } })), device)
        local second = llama.new(llama.config_from_hf(config({ no_rope_layers = { 0, 1 } })), device)
        local first_logits = sm.no_grad(function() return first(ids) end)
        local second_logits = sm.no_grad(function() return second(ids) end)
        assert((first_logits - second_logits):abs():max():get() > 1e-5,
            "mixed NoPE layer placement must affect logits")

        local partial = llama.new(llama.config_from_hf(config({ partial_rotary_factor = 0.5 })), device)
        local full = llama.new(llama.config_from_hf(config({ partial_rotary_factor = 1 })), device)
        local partial_logits = sm.no_grad(function() return partial(ids) end)
        local full_logits = sm.no_grad(function() return full(ids) end)
        assert(partial.rotary:shape()[2] == 4 and full.rotary:shape()[2] == 8)
        assert((partial_logits - full_logits):abs():max():get() > 1e-5,
            "partial rotary factor must alter logits")
        local explicit_positions = tokens({ 0, 1, 2, 3 }, { 1, 4 })
        local same = sm.no_grad(function() return partial(ids, { position_ids = explicit_positions }) end)
        close(partial_logits, same, tolerance, "explicit default positions with partial RoPE")
    end

    do
        local normalized = llama.config_from_hf(config({
            context = 6, max_position_embeddings = 6,
            rope_scaling = { type = "yarn", factor = 2, original_max_position_embeddings = 4 },
            partial_rotary_factor = 0.5, no_rope_layers = { 1, 0 },
        }))
        local model = llama.new(normalized, device)
        local batch_tokens = tokens({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        local default_logits = sm.no_grad(function() return model(batch_tokens) end)
        local positions = tokens({ 0, 1, 2, 0, 1, 2 }, { 2, 3 })
        local explicit_logits = sm.no_grad(function()
            return model(batch_tokens, { position_ids = positions })
        end)
        close(default_logits, explicit_logits, tolerance, "explicit default positions")

        local row_positions = tokens({ 0, 1, 2, 2, 1, 0 }, { 2, 3 })
        local moved = sm.no_grad(function()
            return model(batch_tokens, { position_ids = row_positions })
        end)
        for row = 1, 2 do
            local row_ids = tokens({ row == 1 and 1 or 4, row == 1 and 2 or 5, row == 1 and 3 or 6 }, { 1, 3 })
            local row_pos = tokens({ row == 1 and 0 or 2, 1, row == 1 and 2 or 0 }, { 1, 3 })
            local alone = sm.no_grad(function() return model(row_ids, { position_ids = row_pos }) end)
            close(moved:slice(1, row, row), alone, tolerance, "explicit per-row positions " .. row)
        end

        local packed_ids = tokens({ 1, 2, 3, 4, 5, 6 }, { 1, 6 })
        local document_ids = tokens({ 1, 1, 1, 2, 2, 2 }, { 1, 6 })
        local packed_positions = tokens({ 0, 1, 2, 0, 1, 2 }, { 1, 6 })
        local mask = sm.data.document_mask(document_ids)
        local packed = sm.no_grad(function()
            return model(packed_ids, { position_ids = packed_positions, attention_mask = mask })
        end)
        local changed_ids = tokens({ 7, 8, 9, 4, 5, 6 }, { 1, 6 })
        local changed = sm.no_grad(function()
            return model(changed_ids, { position_ids = packed_positions, attention_mask = mask })
        end)
        close(packed:slice(2, 4, 6), changed:slice(2, 4, 6), tolerance,
            "per-document position resets with document mask")
        local solo_ids = tokens({ 4, 5, 6 }, { 1, 3 })
        local solo_positions = tokens({ 0, 1, 2 }, { 1, 3 })
        local solo = sm.no_grad(function()
            return model(solo_ids, { position_ids = solo_positions })
        end)
        close(packed:slice(2, 4, 6), solo, tolerance, "packed document equals solo document with reset positions")

        local function new_caches()
            local caches = {}
            for layer = 1, 2 do
                caches[layer] = sm.nn.KVCache({ batch = 1, heads = 1, key_depth = 8, value_depth = 8,
                    capacity = 6, device = device })
            end
            return caches
        end
        local full = sm.no_grad(function()
            return model(tokens({ 1, 2, 3 }, { 1, 3 }), { position_ids = tokens({ 0, 1, 2 }, { 1, 3 }) })
        end)
        local caches = new_caches()
        local cached = sm.no_grad(function()
            local first = model(tokens({ 1, 2 }, { 1, 2 }), {
                caches = caches, position_ids = tokens({ 0, 1 }, { 1, 2 }),
            })
            local second = model(tokens({ 3 }, { 1, 1 }), {
                caches = caches, position_ids = tokens({ 2 }, { 1, 1 }),
            })
            return sm.concat({ first, second }, 2)
        end)
        close(cached, full, tolerance, "cached explicit positions")

        check.fails("int32 or int64 tensor on the input device", function()
            model(packed_ids, { position_ids = sm.zeros({ 1, 6 }, { device = device }) })
        end)
        check.fails("must have shape [batch, time]", function()
            model(packed_ids, { position_ids = tokens({ 0, 1, 2, 3, 4, 5 }, { 6 }) })
        end)
        check.fails("must have shape [batch, time]", function()
            model(packed_ids, { position_ids = tokens({ 0, 1, 2, 3, 4, 5 }, { 2, 3 }) })
        end)
    end

    print("PASS " .. device .. " Llama RoPE scaling/partial/NoPE config, round-trips, and explicit position IDs")
end
