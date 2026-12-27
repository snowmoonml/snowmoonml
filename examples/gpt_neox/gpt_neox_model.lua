-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal GPT-NeoX causal decoder adapter with HuggingFace config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_gpt_neox.py / configuration_gpt_neox.py.

local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local model_directory = require("snowmoon.core.model_directory")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local gpt_neox = {}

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

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read GPT-NeoX file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function activation_module(name)
    if name == "relu" then return nn.relu end
    if name == "gelu" then return function(value) return nn.gelu(value, "none") end end
    if name == "gelu_new" then return function(value) return nn.gelu(value) end end
    if name == "silu" then return nn.silu end
    if name == "tanh" then return nn.tanh end
    if name == "selu" then return nn.selu end
    error("unsupported GPT-NeoX hidden_act: " .. tostring(name), 2)
end

local function copy_parameter(target, source, label, check_tied)
    assert(source ~= nil, "missing HF GPT-NeoX tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "GPT-NeoX checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "GPT-NeoX checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "GPT-NeoX checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        if check_tied then
            assert(target:eq(value):all():get(), "HF GPT-NeoX tied output weight does not match its embeddings")
        else
            target:copy_(value)
        end
    end)
end

function gpt_neox.config_from_hf(config)
    assert(type(config) == "table", "HF GPT-NeoX config must be a table")
    assert(config.model_type == nil or config.model_type == "gpt_neox",
        "expected a gpt_neox HuggingFace config")
    local hidden_act = config.hidden_act == nil and "gelu" or config.hidden_act
    assert(hidden_act == "relu" or hidden_act == "gelu" or hidden_act == "gelu_new"
        or hidden_act == "silu" or hidden_act == "tanh" or hidden_act == "selu",
        "GPT-NeoX hidden_act must be relu, gelu, gelu_new, silu, tanh, or selu")
    local rotary_pct = config.rotary_pct == nil and 0.25 or config.rotary_pct
    assert(type(rotary_pct) == "number" and rotary_pct > 0 and rotary_pct <= 1,
        "GPT-NeoX rotary_pct must be finite in (0, 1]")
    local rotary_base = config.rotary_emb_base == nil and 10000 or config.rotary_emb_base
    assert(type(rotary_base) == "number" and rotary_base >= 1 and rotary_base < math.huge,
        "GPT-NeoX rotary_emb_base must be finite and at least 1")
    local max_positions = positive_integer(config.max_position_embeddings or 2048,
        "GPT-NeoX max_position_embeddings")
    local context = config.context == nil and max_positions
        or positive_integer(config.context, "GPT-NeoX context")
    assert(context <= max_positions, "GPT-NeoX context cannot exceed max_position_embeddings")
    local epsilon = config.layer_norm_eps == nil and 1e-5 or config.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-NeoX layer_norm_eps must be positive and finite")
    local initializer = config.initializer_range == nil and 0.02 or config.initializer_range
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "GPT-NeoX initializer_range must be positive and finite")
    local classifier_dropout = config.classifier_dropout == nil and 0.1 or config.classifier_dropout
    assert(type(classifier_dropout) == "number" and classifier_dropout >= 0 and classifier_dropout < 1,
        "GPT-NeoX classifier_dropout must be finite in [0, 1)")
    local parallel = config.use_parallel_residual
    if parallel == nil then parallel = true end
    assert(type(parallel) == "boolean", "GPT-NeoX use_parallel_residual must be a boolean")
    local use_cache = config.use_cache
    if use_cache == nil then use_cache = true end
    assert(type(use_cache) == "boolean", "GPT-NeoX use_cache must be a boolean")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = false end
    assert(type(tie) == "boolean", "GPT-NeoX tie_word_embeddings must be a boolean")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-NeoX dtype must be float32, float64, or bfloat16")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "GPT-NeoX architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "GPT-NeoX architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local head_dim = positive_integer(config.hidden_size, "GPT-NeoX hidden_size")
        / positive_integer(config.num_attention_heads, "GPT-NeoX num_attention_heads")
    assert(head_dim == math.floor(head_dim), "GPT-NeoX hidden_size must be divisible by num_attention_heads")
    return {
        model_type = "gpt_neox",
        vocab_size = positive_integer(config.vocab_size, "GPT-NeoX vocab_size"),
        hidden_size = positive_integer(config.hidden_size, "GPT-NeoX hidden_size"),
        num_hidden_layers = positive_integer(config.num_hidden_layers, "GPT-NeoX num_hidden_layers"),
        num_attention_heads = positive_integer(config.num_attention_heads, "GPT-NeoX num_attention_heads"),
        intermediate_size = positive_integer(config.intermediate_size, "GPT-NeoX intermediate_size"),
        head_dim = head_dim,
        hidden_act = hidden_act, rotary_pct = rotary_pct, rotary_emb_base = rotary_base,
        classifier_dropout = classifier_dropout, max_position_embeddings = max_positions,
        context = context, initializer_range = initializer, layer_norm_eps = epsilon,
        use_cache = use_cache, use_parallel_residual = parallel, tie_word_embeddings = tie,
        bos_token_id = optional_token_id(config.bos_token_id, "GPT-NeoX bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "GPT-NeoX eos_token_id"),
        pad_token_id = optional_token_id(config.pad_token_id, "GPT-NeoX pad_token_id"),
        dtype = format, seed = config.seed, architectures = architectures,
    }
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

function gpt_neox.new(config, device)
    assert(type(config) == "table", "GPT-NeoX config must be a table")
    local vocabulary = positive_integer(config.vocab_size, "GPT-NeoX vocab_size")
    local width = positive_integer(config.hidden_size, "GPT-NeoX hidden_size")
    local heads = positive_integer(config.num_attention_heads, "GPT-NeoX num_attention_heads")
    assert(width % heads == 0, "GPT-NeoX hidden_size must be divisible by num_attention_heads")
    local head_dim = width / heads
    local intermediate = positive_integer(config.intermediate_size, "GPT-NeoX intermediate_size")
    local depth = positive_integer(config.num_hidden_layers, "GPT-NeoX num_hidden_layers")
    local maximum = positive_integer(config.max_position_embeddings or 2048,
        "GPT-NeoX max_position_embeddings")
    local context = config.context == nil and maximum or positive_integer(config.context, "GPT-NeoX context")
    assert(context <= maximum, "GPT-NeoX context cannot exceed max_position_embeddings")
    local rotary_pct = config.rotary_pct == nil and 0.25 or config.rotary_pct
    assert(type(rotary_pct) == "number" and rotary_pct > 0 and rotary_pct <= 1,
        "GPT-NeoX rotary_pct must be finite in (0, 1]")
    local rotary_ndims = math.floor(head_dim * rotary_pct)
    assert(rotary_ndims >= 2 and rotary_ndims <= head_dim and rotary_ndims % 2 == 0,
        "GPT-NeoX rotary_pct must produce an even rotary dimension between 2 and the head width")
    local rotary_base = config.rotary_emb_base == nil and 10000 or config.rotary_emb_base
    assert(type(rotary_base) == "number" and rotary_base >= 1 and rotary_base < math.huge,
        "GPT-NeoX rotary_emb_base must be finite and at least 1")
    local epsilon = config.layer_norm_eps or 1e-5
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-NeoX layer_norm_eps must be positive and finite")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-NeoX dtype must be float32, float64, or bfloat16")
    local activation_name = config.hidden_act or "gelu"
    local act = activation_module(activation_name)
    local parallel = config.use_parallel_residual
    if parallel == nil then parallel = true end
    assert(type(parallel) == "boolean", "GPT-NeoX use_parallel_residual must be a boolean")
    local tie = config.tie_word_embeddings == true
    local classifier_dropout = config.classifier_dropout == nil and 0.1 or config.classifier_dropout
    assert(type(classifier_dropout) == "number" and classifier_dropout >= 0 and classifier_dropout < 1,
        "GPT-NeoX classifier_dropout must be finite in [0, 1)")
    local seed = config.seed == nil and 100 or positive_integer(config.seed, "GPT-NeoX seed")

    local embed = nn.Embedding(vocabulary, width, { seed = seed + 1, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local function attention_forward(self, hidden, rotary, cache, attention_mask)
            local shape = hidden:shape()
            local batch, time = shape[1], shape[2]
            local qkv = self.query_key_value(hidden):reshape({ batch, time, heads, 3, head_dim })
            qkv = qkv:permute({ 1, 3, 2, 4, 5 })
            local query = qkv:select(4, 1)
            local key = qkv:select(4, 2)
            local value = qkv:select(4, 3)
            local rope_options = { tables = rotary, dims = rotary_ndims }
            query = nn.rope(query, rope_options)
            key = nn.rope(key, rope_options)
            local attention_options = { causal = true, cache = cache }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            local attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            local attended_dtype, hidden_dtype = attended:dtype(), hidden:dtype()
            if attended_dtype ~= hidden_dtype then attended = attended:cast(hidden_dtype) end
            attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, width })
            return self.dense(attended)
        end
        local function mlp_forward(self, hidden)
            return self.dense_4h_to_h(self.activate(self.dense_h_to_4h(hidden)))
        end
        local function layer_forward(self, hidden, rotary, cache, attention_mask)
            local attn_output = self.attention(self.input_layernorm(hidden), rotary, cache, attention_mask)
            if parallel then
                local mlp_output = self.mlp(self.post_attention_layernorm(hidden))
                return hidden + attn_output + mlp_output
            end
            local residual = hidden + attn_output
            return residual + self.mlp(self.post_attention_layernorm(residual))
        end
        local layer = Module(layer_forward)
        local attention = Module(attention_forward)
        attention:register_module("query_key_value", nn.Linear(width, 3 * width, {
            seed = seed + index * 20 + 1, device = device, dtype = format,
        }))
        attention:register_module("dense", nn.Linear(width, width, {
            seed = seed + index * 20 + 2, device = device, dtype = format,
        }))
        local mlp = Module(mlp_forward)
        mlp:register_module("dense_h_to_4h", nn.Linear(width, intermediate, {
            seed = seed + index * 20 + 3, device = device, dtype = format,
        }))
        mlp:register_module("dense_4h_to_h", nn.Linear(intermediate, width, {
            seed = seed + index * 20 + 4, device = device, dtype = format,
        }))
        mlp.activate = act
        layer:register_module("input_layernorm", nn.LayerNorm(width, {
            epsilon = epsilon, device = device, dtype = format,
        }))
        layer:register_module("post_attention_layernorm", nn.LayerNorm(width, {
            epsilon = epsilon, device = device, dtype = format,
        }))
        layer:register_module("attention", attention)
        layer:register_module("mlp", mlp)
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end

    local model = Module(function(self, ids, options)
        local shape = ids:shape()
        assert(#shape == 2 and shape[1] > 0 and shape[2] > 0,
            "GPT-NeoX expects [batch, time] token IDs")
        local batch, time = shape[1], shape[2]
        assert(tensor.state(ids).buffer.device == self.embed.weight:device(),
            "GPT-NeoX input IDs must be on the model device")
        local caches, attention_mask, position_ids
        if options ~= nil then
            assert(type(options) == "table", "GPT-NeoX forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask" or key == "position_ids",
                    "unknown GPT-NeoX forward option: " .. tostring(key))
            end
            caches, attention_mask, position_ids = options.caches, options.attention_mask, options.position_ids
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == depth,
                    "GPT-NeoX caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "GPT-NeoX input exceeds context")
        local key_length = offset + time
        local mask_dtype = format == "bfloat16" and "float32" or format
        local mask
        if attention_mask ~= nil then
            local normalized = normalize_attention_mask(attention_mask, batch, time, offset,
                ids:device(), mask_dtype, "GPT-NeoX attention_mask")
            mask = normalized:unsqueeze(2):expand({ batch, time, key_length })
        end
        local rotary
        local table_dtype = format == "float64" and "float64" or "float32"
        if position_ids ~= nil then
            local position_state = tensor.state(position_ids)
            assert(position_state and position_state.buffer.device == ids:device()
                and (position_state.buffer.dtype == "int32" or position_state.buffer.dtype == "int64"),
                "GPT-NeoX position_ids must be an int32 or int64 tensor on the input device")
            assert(#position_state.shape == 2 and position_state.shape[1] == batch
                and position_state.shape[2] == time, "GPT-NeoX position_ids must have shape [batch, time]")
            rotary = nn.rope_tables(position_ids, {
                dims = rotary_ndims, base = rotary_base, device = ids:device(), dtype = table_dtype,
            })
        else
            local tables = self.rotary:slice(1, offset + 1, offset + time)
            if tensor.state(tables).buffer.dtype ~= table_dtype then tables = tables:cast(table_dtype) end
            rotary = tables
        end
        local hidden = self.embed(ids)
        for index = 1, depth do
            hidden = self.layers[index](hidden, rotary, caches and caches[index] or nil, mask)
        end
        hidden = self.final_layer_norm(hidden)
        return self.embed_out(hidden)
    end)
    model:register_module("embed", embed)
    model:register_module("layers", layers)
    model:register_module("final_layer_norm", nn.LayerNorm(width, {
        epsilon = epsilon, device = device, dtype = format,
    }))
    if tie then
        model:register_module("embed_out", nn.Linear(width, vocabulary, {
            seed = seed + 90, device = device, bias = false, dtype = format, weight = embed.weight,
        }))
    else
        model:register_module("embed_out", nn.Linear(width, vocabulary, {
            seed = seed + 90, device = device, bias = false, dtype = format,
        }))
    end
    local table_dtype = format == "float64" and "float64" or "float32"
    model:register_buffer("rotary", nn.rope_tables(context, {
        dims = rotary_ndims, base = rotary_base, device = device, dtype = table_dtype,
    }), { persistent = false })
    local normalized = gpt_neox.config_from_hf({
        model_type = "gpt_neox", vocab_size = vocabulary, hidden_size = width,
        num_hidden_layers = depth, num_attention_heads = heads, intermediate_size = intermediate,
        hidden_act = activation_name, rotary_pct = rotary_pct,
        rotary_emb_base = rotary_base, classifier_dropout = classifier_dropout,
        max_position_embeddings = maximum, context = context,
        initializer_range = config.initializer_range == nil and 0.02 or config.initializer_range,
        layer_norm_eps = epsilon, use_cache = config.use_cache,
        use_parallel_residual = parallel, tie_word_embeddings = tie,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, dtype = format, seed = seed,
        architectures = config.architectures,
    })
    rawset(model, "config", normalized)
    rawset(model, "context", context)
    rawset(model, "_layers", layers)
    return model
end

function gpt_neox.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a GPT-NeoX model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("gpt_neox.embed_in.weight", model.embed.weight)
    put("embed_out.weight", model.embed_out.weight)
    put("gpt_neox.final_layer_norm.weight", model.final_layer_norm.weight)
    put("gpt_neox.final_layer_norm.bias", model.final_layer_norm.bias)
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "gpt_neox.layers." .. (index - 1) .. "."
        for _, name in ipairs({ "input_layernorm", "post_attention_layernorm" }) do
            put(prefix .. name .. ".weight", layer[name].weight)
            put(prefix .. name .. ".bias", layer[name].bias)
        end
        local attention = layer.attention
        put(prefix .. "attention.query_key_value.weight", attention.query_key_value.weight)
        put(prefix .. "attention.query_key_value.bias", attention.query_key_value.bias)
        put(prefix .. "attention.dense.weight", attention.dense.weight)
        put(prefix .. "attention.dense.bias", attention.dense.bias)
        put(prefix .. "mlp.dense_h_to_4h.weight", layer.mlp.dense_h_to_4h.weight)
        put(prefix .. "mlp.dense_h_to_4h.bias", layer.mlp.dense_h_to_4h.bias)
        put(prefix .. "mlp.dense_4h_to_h.weight", layer.mlp.dense_4h_to_h.weight)
        put(prefix .. "mlp.dense_4h_to_h.bias", layer.mlp.dense_4h_to_h.bias)
    end
    return tensors
end

function gpt_neox.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a GPT-NeoX model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "GPT-NeoX weights must be a tensor table or Safetensors path")
    local used = {}
    local prefix
    if tensors["gpt_neox.embed_in.weight"] ~= nil then
        prefix = "gpt_neox."
    elseif tensors["embed_in.weight"] ~= nil then
        prefix = ""
    else
        error("missing HF GPT-NeoX tensor: gpt_neox.embed_in.weight", 0)
    end
    local function take(key, optional)
        if tensors[key] == nil then
            assert(optional, "missing HF GPT-NeoX tensor: " .. key)
            return nil
        end
        used[key] = true
        return tensors[key]
    end
    local embed_key = prefix .. "embed_in.weight"
    copy_parameter(model.embed.weight, take(embed_key), embed_key)
    local tied = config.tie_word_embeddings
    local output_weight = take("embed_out.weight", tied)
    if output_weight ~= nil then
        copy_parameter(model.embed_out.weight, output_weight, "embed_out.weight", tied)
    else
        sm.no_grad(function() model.embed_out.weight:copy_(model.embed.weight) end)
    end
    local final_weight = prefix .. "final_layer_norm.weight"
    local final_bias = prefix .. "final_layer_norm.bias"
    copy_parameter(model.final_layer_norm.weight, take(final_weight), final_weight)
    copy_parameter(model.final_layer_norm.bias, take(final_bias), final_bias)
    local head_dim = config.hidden_size / config.num_attention_heads
    local rotary_ndims = math.floor(head_dim * config.rotary_pct)
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local base = prefix .. "layers." .. (index - 1) .. "."
        for _, name in ipairs({ "input_layernorm", "post_attention_layernorm" }) do
            local weight_key, bias_key = base .. name .. ".weight", base .. name .. ".bias"
            copy_parameter(layer[name].weight, take(weight_key), weight_key)
            copy_parameter(layer[name].bias, take(bias_key), bias_key)
        end
        local attention = layer.attention
        for _, name in ipairs({ "query_key_value", "dense" }) do
            local weight_key, bias_key = base .. "attention." .. name .. ".weight",
                base .. "attention." .. name .. ".bias"
            copy_parameter(attention[name].weight, take(weight_key), weight_key)
            copy_parameter(attention[name].bias, take(bias_key), bias_key)
        end
        for _, name in ipairs({ "dense_h_to_4h", "dense_4h_to_h" }) do
            local weight_key, bias_key = base .. "mlp." .. name .. ".weight",
                base .. "mlp." .. name .. ".bias"
            copy_parameter(layer.mlp[name].weight, take(weight_key), weight_key)
            copy_parameter(layer.mlp[name].bias, take(bias_key), bias_key)
        end
        -- HF checkpoints may include derived causal/rotary buffers; validate shape and ignore.
        local inv = tensors[base .. "attention.rotary_emb.inv_freq"]
        if inv ~= nil then
            used[base .. "attention.rotary_emb.inv_freq"] = true
            local state = assert(tensor.state(inv), "GPT-NeoX rotary inv_freq must be a tensor")
            assert(#state.shape == 1 and state.shape[1] == rotary_ndims / 2,
                "GPT-NeoX checkpoint shape mismatch: " .. base .. "attention.rotary_emb.inv_freq")
        end
        local masked = tensors[base .. "attention.masked_bias"]
        if masked ~= nil then
            used[base .. "attention.masked_bias"] = true
            local state = assert(tensor.state(masked), "GPT-NeoX masked_bias must be a tensor")
            assert((#state.shape == 0) or (#state.shape == 1 and state.shape[1] == 1),
                "GPT-NeoX checkpoint shape mismatch: " .. base .. "attention.masked_bias")
        end
        local causal = tensors[base .. "attention.bias"]
        if causal ~= nil then
            used[base .. "attention.bias"] = true
            local state = assert(tensor.state(causal), "GPT-NeoX causal bias must be a tensor")
            assert(#state.shape == 4 and state.shape[1] == 1 and state.shape[2] == 1
                and state.shape[3] == config.max_position_embeddings
                and state.shape[4] == config.max_position_embeddings,
                "GPT-NeoX checkpoint shape mismatch: " .. base .. "attention.bias")
        end
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF GPT-NeoX tensor: " .. tostring(key))
    end
    return model
end

function gpt_neox.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-NeoX directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-NeoX save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown GPT-NeoX save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a GPT-NeoX model")
    local tensors = gpt_neox.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "GPT-NeoX save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "GPT-NeoX weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "GPT-NeoX output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local data = {
        model_type = "gpt_neox", vocab_size = config.vocab_size, hidden_size = config.hidden_size,
        num_hidden_layers = config.num_hidden_layers, num_attention_heads = config.num_attention_heads,
        intermediate_size = config.intermediate_size, hidden_act = config.hidden_act,
        rotary_pct = config.rotary_pct, rotary_emb_base = config.rotary_emb_base,
        classifier_dropout = config.classifier_dropout,
        max_position_embeddings = config.max_position_embeddings, context = config.context,
        initializer_range = config.initializer_range, layer_norm_eps = config.layer_norm_eps,
        use_cache = config.use_cache, use_parallel_residual = config.use_parallel_residual,
        tie_word_embeddings = config.tie_word_embeddings,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, torch_dtype = config.dtype,
        architectures = config.architectures, seed = config.seed,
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
    assert(type(options) == "table", "GPT-NeoX from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown GPT-NeoX from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = gpt_neox.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "GPT-NeoX context") <= config.max_position_embeddings,
            "GPT-NeoX context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "GPT-NeoX dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "GPT-NeoX weights not found in " .. directory)
    end
    local model = gpt_neox.new(config, options.device)
    return gpt_neox.load_hf_weights(model, directory .. "/" .. weights)
end

function gpt_neox.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-NeoX directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return gpt_neox
