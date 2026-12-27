-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal OPT causal decoder with HuggingFace config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_opt.py / configuration_opt.py.
local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local opt = {}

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

local function dropout_value(value, label, default)
    if value == nil or value == json.null then return default end
    assert(type(value) == "number" and value >= 0 and value < 1 and value == value,
        label .. " must be finite in [0, 1)")
    return value
end

local function activation_name(value)
    local name = value == nil and "relu" or value
    if name == "gelu_pytorch_tanh" then name = "gelu_new" end
    assert(name == "relu" or name == "gelu" or name == "gelu_new"
        or name == "silu" or name == "tanh",
        "OPT activation_function must be relu, gelu, gelu_new, gelu_pytorch_tanh, silu, or tanh")
    return name
end

local function activation_module(name)
    if name == "relu" then return nn.relu end
    if name == "gelu" then return function(value) return nn.gelu(value, "none") end end
    if name == "gelu_new" then return function(value) return nn.gelu(value) end end
    if name == "silu" then return nn.silu end
    return nn.tanh
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read OPT file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

function opt.config_from_hf(config)
    assert(type(config) == "table", "HF OPT config must be a table")
    assert(config.model_type == "opt", "expected an opt HuggingFace config")
    local vocab = positive_integer(config.vocab_size, "OPT vocab_size")
    local hidden = positive_integer(config.hidden_size, "OPT hidden_size")
    local ffn = positive_integer(config.ffn_dim, "OPT ffn_dim")
    local heads = positive_integer(config.num_attention_heads, "OPT num_attention_heads")
    assert(hidden % heads == 0, "OPT hidden_size must be divisible by num_attention_heads")
    local layers = positive_integer(config.num_hidden_layers, "OPT num_hidden_layers")
    local maximum = positive_integer(config.max_position_embeddings, "OPT max_position_embeddings")
    local word_dim = config.word_embed_proj_dim
    if word_dim == nil or word_dim == json.null then word_dim = hidden end
    word_dim = positive_integer(word_dim, "OPT word_embed_proj_dim")
    local do_layer_norm_before = config.do_layer_norm_before
    if do_layer_norm_before == nil then do_layer_norm_before = true end
    assert(type(do_layer_norm_before) == "boolean", "OPT do_layer_norm_before must be a boolean")
    local remove_final_layer_norm = config._remove_final_layer_norm
    if remove_final_layer_norm == nil then remove_final_layer_norm = false end
    assert(type(remove_final_layer_norm) == "boolean", "OPT _remove_final_layer_norm must be a boolean")
    local activation = activation_name(config.activation_function)
    local dropout = dropout_value(config.dropout, "OPT dropout", 0.1)
    local attention_dropout = dropout_value(config.attention_dropout, "OPT attention_dropout", 0)
    local layerdrop = dropout_value(config.layerdrop, "OPT layerdrop", 0)
    local enable_bias = config.enable_bias
    if enable_bias == nil then enable_bias = true end
    assert(type(enable_bias) == "boolean", "OPT enable_bias must be a boolean")
    local affine = config.layer_norm_elementwise_affine
    if affine == nil then affine = true end
    assert(type(affine) == "boolean", "OPT layer_norm_elementwise_affine must be a boolean")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "OPT tie_word_embeddings must be a boolean")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "OPT dtype must be float32, float64, or bfloat16")
    local context = config.context == nil and maximum
        or positive_integer(config.context, "OPT context")
    assert(context <= maximum, "OPT context cannot exceed max_position_embeddings")
    local initializer = config.init_std
    if initializer == nil or initializer == json.null then initializer = config.initializer_range end
    if initializer == nil or initializer == json.null then initializer = 0.02 end
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "OPT init_std must be positive and finite")
    local seed = config.seed
    if seed ~= nil and seed ~= json.null then seed = positive_integer(seed, "OPT seed") end
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "OPT architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "OPT architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local pad_id = optional_token_id(config.pad_token_id, "OPT pad_token_id")
    if pad_id == nil then pad_id = 1 end
    return {
        model_type = "opt", vocab_size = vocab, hidden_size = hidden, ffn_dim = ffn,
        num_attention_heads = heads, head_dim = hidden / heads, num_hidden_layers = layers,
        max_position_embeddings = maximum, context = context, word_embed_proj_dim = word_dim,
        do_layer_norm_before = do_layer_norm_before,
        remove_final_layer_norm = remove_final_layer_norm,
        activation_function = activation, dropout = dropout, attention_dropout = attention_dropout,
        layerdrop = layerdrop, enable_bias = enable_bias, layer_norm_elementwise_affine = affine,
        tie_word_embeddings = tie,
        dtype = format, seed = seed, init_std = initializer,
        bos_token_id = optional_token_id(config.bos_token_id, "OPT bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "OPT eos_token_id"),
        pad_token_id = pad_id, architectures = architectures,
    }
end

local function position_embedding(self, mask, offset, time)
    if mask == nil then
        return self.default_positions:slice(2, offset + 1, offset + time)
    end
    local valid = mask:eq(0):cast("float32")
    local cumulative = sm.cumsum(valid, 2) * valid + 2
    return cumulative:cast("int32"):slice(2, offset + 1, offset + time)
end

function opt.new(config, device)
    assert(type(config) == "table", "OPT config must be a table")
    assert(config.model_type == nil or config.model_type == "opt", "expected an opt config")
    local vocab = positive_integer(config.vocab_size, "OPT vocab_size")
    local hidden = positive_integer(config.hidden_size, "OPT hidden_size")
    local total_ffn = positive_integer(config.ffn_dim or config.intermediate_size, "OPT ffn_dim")
    local heads = positive_integer(config.num_attention_heads, "OPT num_attention_heads")
    assert(hidden % heads == 0, "OPT hidden_size must be divisible by num_attention_heads")
    local head_dim = hidden / heads
    local layers_count = positive_integer(config.num_hidden_layers, "OPT num_hidden_layers")
    local maximum = positive_integer(config.max_position_embeddings, "OPT max_position_embeddings")
    local context = positive_integer(config.context or maximum, "OPT context")
    assert(context <= maximum, "OPT context cannot exceed max_position_embeddings")
    local word_dim = positive_integer(config.word_embed_proj_dim or hidden, "OPT word_embed_proj_dim")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "OPT dtype must be float32, float64, or bfloat16")
    local seed = config.seed == nil and 100 or config.seed
    local bias = config.enable_bias == nil and true or config.enable_bias
    local do_before = config.do_layer_norm_before == nil and true or config.do_layer_norm_before
    local remove_final = config.remove_final_layer_norm == true or config._remove_final_layer_norm == true
    local affine = config.layer_norm_elementwise_affine == nil and true
        or config.layer_norm_elementwise_affine
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "OPT tie_word_embeddings must be a boolean")
    local activation = activation_name(config.activation_function)
    local act = activation_module(activation)

    local embed = nn.Embedding(vocab, word_dim, { seed = seed + 1, device = device, dtype = format })
    local positions = nn.Embedding(maximum + 2, hidden, { seed = seed + 2, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, layers_count do
        local function layer_forward(self, hidden_states, attention_mask, cache)
            local residual = hidden_states
            if self.do_layer_norm_before then hidden_states = self.self_attn_layer_norm(hidden_states) end
            local shape = hidden_states:shape()
            local batch, time = shape[1], shape[2]
            local query = self.q_proj(hidden_states):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(hidden_states):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(hidden_states):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local attention_options = { causal = true, cache = cache }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            local attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            if attended:dtype() ~= hidden_states:dtype() then attended = attended:cast(hidden_states:dtype()) end
            attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, hidden })
            attended = self.out_proj(attended)
            hidden_states = residual + attended
            if not self.do_layer_norm_before then hidden_states = self.self_attn_layer_norm(hidden_states) end
            residual = hidden_states
            if self.do_layer_norm_before then hidden_states = self.final_layer_norm(hidden_states) end
            hidden_states = self.fc2(self.activate(self.fc1(hidden_states)))
            hidden_states = residual + hidden_states
            if not self.do_layer_norm_before then hidden_states = self.final_layer_norm(hidden_states) end
            return hidden_states
        end
        local layer = Module(layer_forward)
        layer.do_layer_norm_before = do_before
        local function layer_norm()
            return nn.LayerNorm(hidden, { epsilon = 1e-5, device = device, dtype = format, affine = affine })
        end
        layer:register_module("self_attn_layer_norm", layer_norm())
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "out_proj" }) do
            layer:register_module(name, nn.Linear(hidden, hidden, { seed = seed + 10 + index, device = device,
                bias = bias, dtype = format }))
        end
        layer:register_module("final_layer_norm", layer_norm())
        layer:register_module("fc1", nn.Linear(hidden, total_ffn, { seed = seed + 50 + index, device = device,
            bias = bias, dtype = format }))
        layer:register_module("fc2", nn.Linear(total_ffn, hidden, { seed = seed + 60 + index, device = device,
            bias = bias, dtype = format }))
        layer.activate = act
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local model = nn.Module(function(self, ids, options)
        local shape = ids:shape()
        assert(#shape == 2 and shape[1] > 0 and shape[2] > 0, "OPT expects [batch, time] token IDs")
        local batch, time = shape[1], shape[2]
        local caches, mask
        if options ~= nil then
            assert(type(options) == "table", "OPT forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask", "unknown OPT forward option: " .. tostring(key))
            end
            caches, mask = options.caches, options.attention_mask
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == layers_count,
                    "OPT caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "OPT input exceeds context")
        local key_length = offset + time
        if mask ~= nil then
            local mask_state = tensor.state(mask)
            assert(mask_state and mask_state.buffer.device == ids:device()
                and (mask_state.buffer.dtype == "float32" or mask_state.buffer.dtype == "float64"
                    or mask_state.buffer.dtype == "bool"),
                "OPT attention_mask must be a float32, float64, or bool tensor on the input device")
            assert(#mask_state.shape == 2 and mask_state.shape[1] == batch
                and (mask_state.shape[2] == key_length or mask_state.shape[2] == time),
                "OPT attention_mask must have shape [batch, time] or [batch, past + time]")
            local mask_dtype = format == "bfloat16" and "float32" or format
            if mask_state.buffer.dtype ~= mask_dtype then mask = mask:cast(mask_dtype) end
            if mask_state.shape[2] == time and offset > 0 then
                mask = mask:pad({ { 0, 0 }, { offset, 0 } }, { value = 0 })
            end
        end
        local position_indices = position_embedding(self, mask, offset, time)
        local hidden_states = self.embed(ids)
        if self.project_in ~= nil then hidden_states = self.project_in(hidden_states) end
        hidden_states = hidden_states + self.positions(position_indices)
        local attention_mask = mask and mask:unsqueeze(2):expand({ batch, time, key_length })
        for index = 1, #self.layers do
            hidden_states = self.layers[index](hidden_states, attention_mask, caches and caches[index] or nil)
        end
        if self.final_norm ~= nil then hidden_states = self.final_norm(hidden_states) end
        if self.project_out ~= nil then hidden_states = self.project_out(hidden_states) end
        return self.head(hidden_states)
    end)
    model:register_module("embed", embed)
    model:register_module("positions", positions)
    if word_dim ~= hidden then
        model:register_module("project_in", nn.Linear(word_dim, hidden, { seed = seed + 3,
            device = device, bias = false, dtype = format }))
        model:register_module("project_out", nn.Linear(hidden, word_dim, { seed = seed + 4,
            device = device, bias = false, dtype = format }))
    end
    model:register_module("layers", layers)
    if do_before and not remove_final then
        model:register_module("final_norm", nn.LayerNorm(hidden, { epsilon = 1e-5, device = device,
            dtype = format, affine = affine }))
    end
    model:register_module("head", nn.Linear(word_dim, vocab, { seed = seed + 70, device = device,
        bias = false, dtype = format, weight = tie and embed.weight or nil }))
    model:register_buffer("default_positions",
        sm.arange(3, maximum + 3, { device = device, dtype = "int32" }):reshape({ 1, maximum }),
        { persistent = false })
    local normalized = opt.config_from_hf({
        model_type = "opt", vocab_size = vocab, hidden_size = hidden, ffn_dim = total_ffn,
        num_attention_heads = heads, num_hidden_layers = layers_count,
        max_position_embeddings = maximum, word_embed_proj_dim = word_dim,
        do_layer_norm_before = do_before, _remove_final_layer_norm = remove_final,
        activation_function = activation, enable_bias = bias,
        layer_norm_elementwise_affine = affine, tie_word_embeddings = tie,
        dtype = format, seed = seed, context = context,
        dropout = config.dropout, attention_dropout = config.attention_dropout, layerdrop = config.layerdrop,
        init_std = config.init_std or config.initializer_range,
        pad_token_id = config.pad_token_id, bos_token_id = config.bos_token_id,
        eos_token_id = config.eos_token_id, architectures = config.architectures,
    })
    rawset(model, "config", normalized)
    rawset(model, "_layers", layers)
    return model
end

local function copy_parameter(target, source, label, check_tied)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "OPT checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "OPT checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "OPT checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        if check_tied then
            assert(target:eq(value):all():get(), "HF OPT tied head does not match its embeddings")
        else
            target:copy_(value)
        end
    end)
end

function opt.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected an OPT model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "OPT weights must be a tensor table or Safetensors path")
    local used = {}
    local function take(key)
        used[key] = true
        return assert(tensors[key], "missing HF OPT tensor: " .. key)
    end
    copy_parameter(model.embed.weight, take("model.decoder.embed_tokens.weight"),
        "model.decoder.embed_tokens.weight")
    copy_parameter(model.positions.weight, take("model.decoder.embed_positions.weight"),
        "model.decoder.embed_positions.weight")
    if model.project_in ~= nil then
        copy_parameter(model.project_in.weight, take("model.decoder.project_in.weight"),
            "model.decoder.project_in.weight")
        copy_parameter(model.project_out.weight, take("model.decoder.project_out.weight"),
            "model.decoder.project_out.weight")
    end
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "model.decoder.layers." .. index
        local function copy_norm(module, key_prefix)
            if module.weight ~= nil then
                for _, name in ipairs({ "weight", "bias" }) do
                    local key = key_prefix .. "." .. name
                    copy_parameter(module[name], take(key), key)
                end
            end
        end
        copy_norm(block.self_attn_layer_norm, prefix .. ".self_attn_layer_norm")
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "out_proj" }) do
            local key = prefix .. ".self_attn." .. name .. ".weight"
            copy_parameter(block[name].weight, take(key), key)
            if config.enable_bias then
                local bias_key = prefix .. ".self_attn." .. name .. ".bias"
                copy_parameter(block[name].bias, take(bias_key), bias_key)
            end
        end
        copy_norm(block.final_layer_norm, prefix .. ".final_layer_norm")
        for _, name in ipairs({ "fc1", "fc2" }) do
            local key = prefix .. "." .. name .. ".weight"
            copy_parameter(block[name].weight, take(key), key)
            if config.enable_bias then
                local bias_key = prefix .. "." .. name .. ".bias"
                copy_parameter(block[name].bias, take(bias_key), bias_key)
            end
        end
    end
    if model.final_norm ~= nil and model.final_norm.weight ~= nil then
        for _, name in ipairs({ "weight", "bias" }) do
            local key = "model.decoder.final_layer_norm." .. name
            copy_parameter(model.final_norm[name], take(key), key)
        end
    end
    if tensors["lm_head.weight"] ~= nil then
        copy_parameter(model.head.weight, take("lm_head.weight"), "lm_head.weight", config.tie_word_embeddings)
    elseif not config.tie_word_embeddings then
        error("missing HF OPT tensor: lm_head.weight", 0)
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF OPT tensor: " .. tostring(key))
    end
    return model
end

function opt.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected an OPT model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("model.decoder.embed_tokens.weight", model.embed.weight)
    put("model.decoder.embed_positions.weight", model.positions.weight)
    if model.project_in ~= nil then
        put("model.decoder.project_in.weight", model.project_in.weight)
        put("model.decoder.project_out.weight", model.project_out.weight)
    end
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "model.decoder.layers." .. index
        if block.self_attn_layer_norm.weight ~= nil then
            put(prefix .. ".self_attn_layer_norm.weight", block.self_attn_layer_norm.weight)
            put(prefix .. ".self_attn_layer_norm.bias", block.self_attn_layer_norm.bias)
        end
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "out_proj" }) do
            put(prefix .. ".self_attn." .. name .. ".weight", block[name].weight)
            if config.enable_bias then put(prefix .. ".self_attn." .. name .. ".bias", block[name].bias) end
        end
        if block.final_layer_norm.weight ~= nil then
            put(prefix .. ".final_layer_norm.weight", block.final_layer_norm.weight)
            put(prefix .. ".final_layer_norm.bias", block.final_layer_norm.bias)
        end
        for _, name in ipairs({ "fc1", "fc2" }) do
            put(prefix .. "." .. name .. ".weight", block[name].weight)
            if config.enable_bias then put(prefix .. "." .. name .. ".bias", block[name].bias) end
        end
    end
    if model.final_norm ~= nil and model.final_norm.weight ~= nil then
        put("model.decoder.final_layer_norm.weight", model.final_norm.weight)
        put("model.decoder.final_layer_norm.bias", model.final_norm.bias)
    end
    if not config.tie_word_embeddings then put("lm_head.weight", model.head.weight) end
    return tensors
end

function opt.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "OPT directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "OPT save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown OPT save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected an OPT model")
    local tensors = opt.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "OPT save_pretrained weights must be a nonempty path")
    local weight_path = files.destination(directory .. "/" .. weights)
    local config_path = files.destination(directory .. "/config.json")
    assert(weight_path ~= config_path, "OPT weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "OPT output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local table = {
        model_type = "opt", vocab_size = config.vocab_size, hidden_size = config.hidden_size,
        ffn_dim = config.ffn_dim, num_attention_heads = config.num_attention_heads,
        num_hidden_layers = config.num_hidden_layers,
        max_position_embeddings = config.max_position_embeddings,
        word_embed_proj_dim = config.word_embed_proj_dim,
        do_layer_norm_before = config.do_layer_norm_before,
        _remove_final_layer_norm = config.remove_final_layer_norm,
        activation_function = config.activation_function, dropout = config.dropout,
        attention_dropout = config.attention_dropout, layerdrop = config.layerdrop,
        enable_bias = config.enable_bias, tie_word_embeddings = config.tie_word_embeddings,
        layer_norm_elementwise_affine = config.layer_norm_elementwise_affine,
        init_std = config.init_std, torch_dtype = config.dtype, context = config.context,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, architectures = config.architectures,
    }
    local content = json.encode(table) .. "\n"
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
    assert(type(options) == "table", "OPT from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown OPT from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    -- Earlier Snowmoon exports used separate head weights and always wrote context.
    if raw_config.tie_word_embeddings == nil and raw_config.context ~= nil then raw_config.tie_word_embeddings = false end
    local config = opt.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "OPT context") <= config.max_position_embeddings,
            "OPT context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "OPT dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "OPT weights not found in " .. directory)
    end
    local model = opt.new(config, options.device)
    return opt.load_hf_weights(model, directory .. "/" .. weights)
end

function opt.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "OPT directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return opt
