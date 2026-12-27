-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal BLOOM causal decoder adapter with ALiBi attention and HuggingFace
-- config/state-dict mapping. Architecture reference: transformers 4.30.2
-- modeling_bloom.py / configuration_bloom.py.

local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local model_directory = require("snowmoon.core.model_directory")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local bloom = {}

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function optional_token_id(value, label)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
        label .. " must be a non-negative exact integer")
    return value
end

local function probability(value, label)
    assert(type(value) == "number" and value >= 0 and value < 1,
        label .. " must be a finite number in [0, 1)")
    return value
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read BLOOM file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function copy_parameter(target, source, label, check_tied)
    assert(source ~= nil, "missing HF BLOOM tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "BLOOM checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "BLOOM checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "BLOOM checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        if check_tied then
            assert(target:eq(value):all():get(), "HF BLOOM tied output weight does not match its embeddings")
        else
            target:copy_(value)
        end
    end)
end

local function consistent_alias(config, primary, alias, label)
    local left, right = config[primary], config[alias]
    if left ~= nil and right ~= nil then
        assert(left == right, "BLOOM " .. label .. " aliases disagree")
    end
    local value = left ~= nil and left or right
    return positive_integer(value, "BLOOM " .. label)
end

function bloom.config_from_hf(config)
    assert(type(config) == "table", "HF BLOOM config must be a table")
    assert(config.model_type == nil or config.model_type == "bloom",
        "expected a bloom HuggingFace config")
    local vocab_size = positive_integer(config.vocab_size, "BLOOM vocab_size")
    local hidden_size = consistent_alias(config, "hidden_size", "n_embed", "hidden_size")
    local layers = consistent_alias(config, "num_hidden_layers", "n_layer", "num_hidden_layers")
    local heads = consistent_alias(config, "num_attention_heads", "n_head", "num_attention_heads")
    assert(hidden_size % heads == 0, "BLOOM hidden_size must be divisible by num_attention_heads")
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "BLOOM layer_norm_epsilon must be positive and finite")
    local initializer = config.initializer_range == nil and 0.02 or config.initializer_range
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "BLOOM initializer_range must be positive and finite")
    local hidden_dropout = probability(config.hidden_dropout == nil and 0 or config.hidden_dropout,
        "BLOOM hidden_dropout")
    local attention_dropout = probability(config.attention_dropout == nil and 0 or config.attention_dropout,
        "BLOOM attention_dropout")
    local residual_post_norm = config.apply_residual_connection_post_layernorm
    if residual_post_norm == nil then residual_post_norm = false end
    assert(type(residual_post_norm) == "boolean",
        "BLOOM apply_residual_connection_post_layernorm must be a boolean")
    local pretraining_tp = config.pretraining_tp
    if pretraining_tp == nil then pretraining_tp = 1 end
    assert(pretraining_tp == 1, "BLOOM pretraining_tp must be 1")
    local slow_but_exact = config.slow_but_exact
    if slow_but_exact == nil then slow_but_exact = false end
    assert(type(slow_but_exact) == "boolean", "BLOOM slow_but_exact must be a boolean")
    local use_cache = config.use_cache
    if use_cache == nil then use_cache = true end
    assert(type(use_cache) == "boolean", "BLOOM use_cache must be a boolean")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "BLOOM tie_word_embeddings must be a boolean")
    local maximum = config.max_position_embeddings or config.n_positions or 2048
    maximum = positive_integer(maximum, "BLOOM max_position_embeddings")
    local context = config.context == nil and maximum
        or positive_integer(config.context, "BLOOM context")
    assert(context <= maximum, "BLOOM context cannot exceed max_position_embeddings")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BLOOM dtype must be float32, float64, or bfloat16")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "BLOOM architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "BLOOM architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        model_type = "bloom", vocab_size = vocab_size, hidden_size = hidden_size,
        num_hidden_layers = layers, num_attention_heads = heads, head_dim = hidden_size / heads,
        max_position_embeddings = maximum, context = context, layer_norm_epsilon = epsilon,
        initializer_range = initializer, hidden_dropout = hidden_dropout,
        attention_dropout = attention_dropout,
        apply_residual_connection_post_layernorm = residual_post_norm,
        pretraining_tp = pretraining_tp, slow_but_exact = slow_but_exact, use_cache = use_cache,
        tie_word_embeddings = tie,
        bos_token_id = optional_token_id(config.bos_token_id, "BLOOM bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "BLOOM eos_token_id"),
        pad_token_id = optional_token_id(config.pad_token_id, "BLOOM pad_token_id"),
        dtype = format, seed = config.seed, architectures = architectures,
    }
end

local function alibi_slopes(heads)
    local closest = 1
    local power = 0
    while closest * 2 <= heads do closest = closest * 2 power = power + 1 end
    local base = 2 ^ (-(2 ^ (-(power - 3))))
    local values = {}
    for index = 1, closest do values[#values + 1] = base ^ index end
    if closest ~= heads then
        local extra_base = 2 ^ (-(2 ^ (-((power + 1) - 3))))
        local remaining = math.min(closest, heads - closest)
        for index = 1, remaining do
            values[#values + 1] = extra_base ^ (2 * index - 1)
        end
    end
    assert(#values == heads)
    return values
end

local function normalize_attention_mask(mask, batch, time, offset, device, mask_dtype, name)
    local state = assert(tensor.state(mask), name .. " must be a tensor")
    assert(state.buffer.device == device, name .. " must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64" or state.buffer.dtype == "bool",
        name .. " must be float32, float64, or bool")
    assert(#state.shape == 2 and state.shape[1] == batch,
        name .. " must have shape [batch, time] or [batch, past + time]")
    local value = state.buffer.dtype == mask_dtype and mask or mask:cast(mask_dtype)
    local key_length = offset + time
    if state.shape[2] == time and offset > 0 then
        value = value:pad({ { 0, 0 }, { offset, 0 } }, { value = 0 })
    else
        assert(state.shape[2] == key_length or (offset == 0 and state.shape[2] == time),
            name .. " must have shape [batch, time] or [batch, past + time]")
    end
    return value
end

function bloom.new(config, device)
    assert(type(config) == "table", "BLOOM config must be a table")
    local vocabulary = positive_integer(config.vocab_size, "BLOOM vocab_size")
    local width = positive_integer(config.hidden_size, "BLOOM hidden_size")
    local heads = positive_integer(config.num_attention_heads, "BLOOM num_attention_heads")
    assert(width % heads == 0, "BLOOM hidden_size must be divisible by num_attention_heads")
    local head_dim = width / heads
    local depth = positive_integer(config.num_hidden_layers, "BLOOM num_hidden_layers")
    local maximum = positive_integer(config.max_position_embeddings or 2048,
        "BLOOM max_position_embeddings")
    local context = config.context == nil and maximum or positive_integer(config.context, "BLOOM context")
    assert(context <= maximum, "BLOOM context cannot exceed max_position_embeddings")
    local epsilon = config.layer_norm_epsilon or 1e-5
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "BLOOM layer_norm_epsilon must be positive and finite")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BLOOM dtype must be float32, float64, or bfloat16")
    local hidden_dropout = probability(config.hidden_dropout == nil and 0 or config.hidden_dropout,
        "BLOOM hidden_dropout")
    local attention_dropout = probability(config.attention_dropout == nil and 0 or config.attention_dropout,
        "BLOOM attention_dropout")
    local residual_post_norm = config.apply_residual_connection_post_layernorm == true
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    local seed = config.seed == nil and 100 or positive_integer(config.seed, "BLOOM seed")
    local mask_dtype = format == "bfloat16" and "float32" or format

    local embed = nn.Embedding(vocabulary, width, { seed = seed + 1, device = device, dtype = format })
    local embed_norm = nn.LayerNorm(width, { epsilon = epsilon, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local function attention_forward(self, hidden, alibi, cache, attention_mask)
            local shape = hidden:shape()
            local batch, time = shape[1], shape[2]
            local fused = self.query_key_value(hidden):reshape({ batch, time, heads, 3, head_dim })
            fused = fused:permute({ 1, 3, 2, 4, 5 })
            local query = fused:select(4, 1)
            local key = fused:select(4, 2)
            local value = fused:select(4, 3)
            local attention_options = { causal = true, cache = cache, bias = alibi }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            local attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            if self._attention_dropout_probability > 0 and cache == nil then
                attended = self.attention_dropout(attended)
            end
            local attended_dtype, hidden_dtype = attended:dtype(), hidden:dtype()
            if attended_dtype ~= hidden_dtype then attended = attended:cast(hidden_dtype) end
            attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, width })
            return self.dense(attended)
        end
        local function mlp_forward(self, hidden)
            return self.dense_4h_to_h(self.gelu(self.dense_h_to_4h(hidden)))
        end
        local function layer_forward(self, hidden, alibi, cache, attention_mask)
            local normed = self.input_layernorm(hidden)
            local residual = self.apply_residual_connection_post_layernorm and normed or hidden
            local attended = self.attention(normed, alibi, cache, attention_mask)
            if self._hidden_dropout_probability > 0 then
                attended = self.attention_dropout(attended)
            end
            local attention_output = residual + attended
            local post = self.post_attention_layernorm(attention_output)
            local feed_residual = self.apply_residual_connection_post_layernorm and post or attention_output
            local feed = self.mlp(post)
            if self._hidden_dropout_probability > 0 then feed = self.feed_dropout(feed) end
            return feed_residual + feed
        end
        local layer = Module(layer_forward)
        local attention = Module(attention_forward)
        attention:register_module("query_key_value", nn.Linear(width, 3 * width, {
            seed = seed + index * 20 + 1, device = device, dtype = format,
        }))
        attention:register_module("dense", nn.Linear(width, width, {
            seed = seed + index * 20 + 2, device = device, dtype = format,
        }))
        attention._attention_dropout_probability = attention_dropout
        if attention_dropout > 0 then
            attention:register_module("attention_dropout", nn.Dropout(attention_dropout, {
                seed = seed + index * 20 + 5,
            }))
        end
        local mlp = Module(mlp_forward)
        mlp:register_module("dense_h_to_4h", nn.Linear(width, 4 * width, {
            seed = seed + index * 20 + 3, device = device, dtype = format,
        }))
        mlp:register_module("dense_4h_to_h", nn.Linear(4 * width, width, {
            seed = seed + index * 20 + 4, device = device, dtype = format,
        }))
        mlp:register_module("gelu", nn.GELU("tanh"))
        layer:register_module("input_layernorm", nn.LayerNorm(width, {
            epsilon = epsilon, device = device, dtype = format,
        }))
        layer:register_module("post_attention_layernorm", nn.LayerNorm(width, {
            epsilon = epsilon, device = device, dtype = format,
        }))
        layer:register_module("attention", attention)
        layer:register_module("mlp", mlp)
        layer.apply_residual_connection_post_layernorm = residual_post_norm
        layer._hidden_dropout_probability = hidden_dropout
        if hidden_dropout > 0 then
            layer:register_module("attention_dropout", nn.Dropout(hidden_dropout, {
                seed = seed + index * 20 + 6,
            }))
            layer:register_module("feed_dropout", nn.Dropout(hidden_dropout, {
                seed = seed + index * 20 + 7,
            }))
        end
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end

    local model = Module(function(self, ids, options)
        local shape = ids:shape()
        assert(#shape == 2 and shape[1] > 0 and shape[2] > 0,
            "BLOOM expects [batch, time] token IDs")
        local batch, time = shape[1], shape[2]
        assert(tensor.state(ids).buffer.device == self.embed.weight:device(),
            "BLOOM input IDs must be on the model device")
        local caches, attention_mask
        if options ~= nil then
            assert(type(options) == "table", "BLOOM forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask",
                    "unknown BLOOM forward option: " .. tostring(key))
            end
            caches, attention_mask = options.caches, options.attention_mask
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == depth,
                    "BLOOM caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "BLOOM input exceeds context")
        local key_length = offset + time
        local normalized_mask, positions
        if attention_mask ~= nil then
            normalized_mask = normalize_attention_mask(attention_mask, batch, time, offset,
                ids:device(), mask_dtype, "BLOOM attention_mask")
            local valid = normalized_mask:eq(0):cast(mask_dtype)
            positions = (valid:cumsum(2) - 1) * valid
        else
            positions = self.alibi_positions:slice(1, 1, key_length):reshape({ 1, key_length })
        end
        local alibi = positions:unsqueeze(2) * self.alibi_slopes:reshape({ 1, heads, 1 })
        alibi = alibi:unsqueeze(3)
        local mask
        if normalized_mask ~= nil then
            mask = normalized_mask:unsqueeze(2):expand({ batch, time, key_length })
        end
        local hidden = self.word_embeddings_layernorm(self.embed(ids))
        for index = 1, depth do
            hidden = self.layers[index](hidden, alibi, caches and caches[index] or nil, mask)
        end
        hidden = self.ln_f(hidden)
        return self.lm_head(hidden)
    end)
    model:register_module("embed", embed)
    model:register_module("word_embeddings_layernorm", embed_norm)
    model:register_module("layers", layers)
    model:register_module("ln_f", nn.LayerNorm(width, {
        epsilon = epsilon, device = device, dtype = format,
    }))
    if tie then
        model:register_module("lm_head", nn.Linear(width, vocabulary, {
            seed = seed + 90, device = device, bias = false, dtype = format, weight = embed.weight,
        }))
    else
        model:register_module("lm_head", nn.Linear(width, vocabulary, {
            seed = seed + 90, device = device, bias = false, dtype = format,
        }))
    end
    local slope_values = alibi_slopes(heads)
    local slope_tensor = sm.tensor(slope_values, { heads }, { device = device, dtype = "float32" })
    if mask_dtype ~= "float32" then slope_tensor = slope_tensor:cast(mask_dtype) end
    model:register_buffer("alibi_slopes", slope_tensor, { persistent = false })
    model:register_buffer("alibi_positions", sm.arange(0, context, 1, {
        device = device, dtype = mask_dtype,
    }), { persistent = false })
    local normalized = bloom.config_from_hf({
        model_type = "bloom", vocab_size = vocabulary, hidden_size = width,
        num_hidden_layers = depth, num_attention_heads = heads,
        layer_norm_epsilon = epsilon,
        initializer_range = config.initializer_range == nil and 0.02 or config.initializer_range,
        hidden_dropout = hidden_dropout, attention_dropout = attention_dropout,
        apply_residual_connection_post_layernorm = residual_post_norm,
        pretraining_tp = config.pretraining_tp or 1, slow_but_exact = config.slow_but_exact,
        use_cache = config.use_cache, tie_word_embeddings = tie,
        max_position_embeddings = maximum, context = context,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, dtype = format, seed = seed,
        architectures = config.architectures,
    })
    rawset(model, "config", normalized)
    rawset(model, "context", context)
    rawset(model, "_layers", layers)
    return model
end

function bloom.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a BLOOM model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("word_embeddings.weight", model.embed.weight)
    put("word_embeddings_layernorm.weight", model.word_embeddings_layernorm.weight)
    put("word_embeddings_layernorm.bias", model.word_embeddings_layernorm.bias)
    put("ln_f.weight", model.ln_f.weight)
    put("ln_f.bias", model.ln_f.bias)
    if not config.tie_word_embeddings then put("lm_head.weight", model.lm_head.weight) end
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "h." .. (index - 1) .. "."
        for _, name in ipairs({ "input_layernorm", "post_attention_layernorm" }) do
            put(prefix .. name .. ".weight", layer[name].weight)
            put(prefix .. name .. ".bias", layer[name].bias)
        end
        local attention = layer.attention
        put(prefix .. "self_attention.query_key_value.weight", attention.query_key_value.weight)
        put(prefix .. "self_attention.query_key_value.bias", attention.query_key_value.bias)
        put(prefix .. "self_attention.dense.weight", attention.dense.weight)
        put(prefix .. "self_attention.dense.bias", attention.dense.bias)
        put(prefix .. "mlp.dense_h_to_4h.weight", layer.mlp.dense_h_to_4h.weight)
        put(prefix .. "mlp.dense_h_to_4h.bias", layer.mlp.dense_h_to_4h.bias)
        put(prefix .. "mlp.dense_4h_to_h.weight", layer.mlp.dense_4h_to_h.weight)
        put(prefix .. "mlp.dense_4h_to_h.bias", layer.mlp.dense_4h_to_h.bias)
    end
    return tensors
end

function bloom.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a BLOOM model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "BLOOM weights must be a tensor table or Safetensors path")
    local used = {}
    local prefix
    local prefixed = tensors["transformer.word_embeddings.weight"] ~= nil
        or tensors["transformer.ln_f.weight"] ~= nil
    local bare = tensors["word_embeddings.weight"] ~= nil or tensors["ln_f.weight"] ~= nil
    if prefixed and bare then error("BLOOM checkpoint mixes prefixed and bare tensor names", 0) end
    if prefixed then prefix = "transformer." elseif bare then prefix = "" else
        error("missing HF BLOOM tensor: word_embeddings.weight", 0)
    end
    local function take(key, optional)
        if tensors[key] == nil then
            assert(optional, "missing HF BLOOM tensor: " .. key)
            return nil
        end
        used[key] = true
        return tensors[key]
    end
    copy_parameter(model.embed.weight, take(prefix .. "word_embeddings.weight"),
        prefix .. "word_embeddings.weight")
    for _, name in ipairs({ "word_embeddings_layernorm", "ln_f" }) do
        local module = name == "ln_f" and model.ln_f or model.word_embeddings_layernorm
        local weight_key, bias_key = prefix .. name .. ".weight", prefix .. name .. ".bias"
        copy_parameter(module.weight, take(weight_key), weight_key)
        copy_parameter(module.bias, take(bias_key), bias_key)
    end
    local tied = config.tie_word_embeddings
    local output_key = prefix .. "lm_head.weight"
    local output_weight = take(output_key, tied)
    if output_weight ~= nil then
        copy_parameter(model.lm_head.weight, output_weight, output_key, tied)
    else
        sm.no_grad(function() model.lm_head.weight:copy_(model.embed.weight) end)
    end
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local base = prefix .. "h." .. (index - 1) .. "."
        for _, name in ipairs({ "input_layernorm", "post_attention_layernorm" }) do
            local weight_key, bias_key = base .. name .. ".weight", base .. name .. ".bias"
            copy_parameter(layer[name].weight, take(weight_key), weight_key)
            copy_parameter(layer[name].bias, take(bias_key), bias_key)
        end
        local attention = layer.attention
        for _, name in ipairs({ "query_key_value", "dense" }) do
            local weight_key, bias_key = base .. "self_attention." .. name .. ".weight",
                base .. "self_attention." .. name .. ".bias"
            copy_parameter(attention[name].weight, take(weight_key), weight_key)
            copy_parameter(attention[name].bias, take(bias_key), bias_key)
        end
        for _, name in ipairs({ "dense_h_to_4h", "dense_4h_to_h" }) do
            local weight_key, bias_key = base .. "mlp." .. name .. ".weight",
                base .. "mlp." .. name .. ".bias"
            copy_parameter(layer.mlp[name].weight, take(weight_key), weight_key)
            copy_parameter(layer.mlp[name].bias, take(bias_key), bias_key)
        end
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF BLOOM tensor: " .. tostring(key))
    end
    return model
end

function bloom.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "BLOOM directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "BLOOM save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown BLOOM save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a BLOOM model")
    local tensors = bloom.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "BLOOM save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "BLOOM weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "BLOOM output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local data = {
        model_type = "bloom", architectures = config.architectures,
        vocab_size = config.vocab_size, hidden_size = config.hidden_size,
        n_embed = config.hidden_size, num_hidden_layers = config.num_hidden_layers,
        n_layer = config.num_hidden_layers, num_attention_heads = config.num_attention_heads,
        n_head = config.num_attention_heads,
        max_position_embeddings = config.max_position_embeddings, context = config.context,
        layer_norm_epsilon = config.layer_norm_epsilon,
        initializer_range = config.initializer_range, hidden_dropout = config.hidden_dropout,
        attention_dropout = config.attention_dropout,
        apply_residual_connection_post_layernorm = config.apply_residual_connection_post_layernorm,
        pretraining_tp = config.pretraining_tp, slow_but_exact = config.slow_but_exact,
        use_cache = config.use_cache, tie_word_embeddings = config.tie_word_embeddings,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, torch_dtype = config.dtype,
        seed = config.seed,
    }
    local content = json.encode(data) .. "\n"
    model_directory.publish(directory, options.overwrite == true,
        function(staging)
            local staged_config = staging .. "/config.json"
            local staged_weight = model_directory.weight_output(staging, weights, options.overwrite == true)
            files.atomic_write(staged_config, function(file)
                assert(file:write(content))
                assert(file:flush())
                sm.checkpoint.write_tensors(staged_weight, cpu_tensors, write_options)
            end, options.overwrite == true, true)
        end)
    return weight_path
end

local function load_pretrained(directory, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "BLOOM from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown BLOOM from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = bloom.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "BLOOM context") <= config.max_position_embeddings,
            "BLOOM context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "BLOOM dtype must be float32, float64, or bfloat16")
        config.dtype = options.dtype
    end
    local weights = options.weights
    if weights == nil then
        for _, candidate in ipairs({ "model.safetensors", "model.safetensors.index.json",
            "engine.safetensors", "engine.safetensors.index.json" }) do
            local path = directory .. "/" .. candidate
            local file = io.open(path, "rb")
            if file ~= nil then file:close() weights = candidate break end
        end
        assert(weights ~= nil, "BLOOM weights not found in " .. directory)
    end
    local model = bloom.new(config, options.device)
    return bloom.load_hf_weights(model, directory .. "/" .. weights)
end

function bloom.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "BLOOM directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return bloom
