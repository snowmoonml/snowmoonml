-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal GPT-J causal decoder with HuggingFace config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_gptj.py / configuration_gptj.py.
local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local gptj = {}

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
    local name = value == nil and "gelu_new" or value
    if name == "gelu_pytorch_tanh" then name = "gelu_new" end
    assert(name == "gelu_new" or name == "gelu" or name == "relu"
        or name == "silu" or name == "tanh",
        "GPT-J activation_function must be gelu_new, gelu, gelu_pytorch_tanh, relu, silu, or tanh")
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
    local file = assert(io.open(path, "rb"), "cannot read GPT-J file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

function gptj.config_from_hf(config)
    assert(type(config) == "table", "HF GPT-J config must be a table")
    assert(config.model_type == "gptj", "expected a gptj HuggingFace config")
    local vocab = positive_integer(config.vocab_size, "GPT-J vocab_size")
    local width = positive_integer(config.n_embd ~= nil and config.n_embd or config.hidden_size,
        "GPT-J n_embd")
    local layers = positive_integer(config.n_layer ~= nil and config.n_layer or config.num_hidden_layers,
        "GPT-J n_layer")
    local heads = positive_integer(config.n_head ~= nil and config.n_head or config.num_attention_heads,
        "GPT-J n_head")
    assert(width % heads == 0, "GPT-J n_embd must be divisible by n_head")
    local head_dim = width / heads
    local positions = positive_integer(config.n_positions ~= nil and config.n_positions
        or config.max_position_embeddings, "GPT-J n_positions")
    local inner = config.n_inner
    if inner == nil or inner == json.null then inner = 4 * width end
    inner = positive_integer(inner, "GPT-J n_inner")
    local rotary_dim = config.rotary_dim
    if rotary_dim == nil or rotary_dim == json.null then rotary_dim = math.min(64, head_dim) end
    rotary_dim = positive_integer(rotary_dim, "GPT-J rotary_dim")
    assert(rotary_dim <= head_dim and rotary_dim % 2 == 0,
        "GPT-J rotary_dim must be an even integer no larger than the attention head width")
    local activation = activation_name(config.activation_function)
    local dropout = dropout_value(config.resid_pdrop, "GPT-J resid_pdrop", 0)
    local embd_dropout = dropout_value(config.embd_pdrop, "GPT-J embd_pdrop", 0)
    local attn_dropout = dropout_value(config.attn_pdrop, "GPT-J attn_pdrop", 0)
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-J layer_norm_epsilon must be positive and finite")
    local initializer = config.initializer_range
    if initializer == nil or initializer == json.null then initializer = 0.02 end
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "GPT-J initializer_range must be positive and finite")
    assert(config.tie_word_embeddings == nil or type(config.tie_word_embeddings) == "boolean",
        "GPT-J tie_word_embeddings must be a boolean")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-J dtype must be float32, float64, or bfloat16")
    local context = config.context == nil and positions
        or positive_integer(config.context, "GPT-J context")
    assert(context <= positions, "GPT-J context cannot exceed n_positions")
    local seed = config.seed
    if seed ~= nil and seed ~= json.null then seed = positive_integer(seed, "GPT-J seed") end
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "GPT-J architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "GPT-J architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        model_type = "gptj", vocab_size = vocab, hidden_size = width, num_attention_heads = heads,
        head_dim = head_dim, intermediate_size = inner, num_hidden_layers = layers,
        max_position_embeddings = positions, context = context, rotary_dim = rotary_dim,
        activation_function = activation, layer_norm_epsilon = epsilon,
        tie_word_embeddings = config.tie_word_embeddings == true,
        resid_pdrop = dropout, embd_pdrop = embd_dropout, attn_pdrop = attn_dropout,
        dtype = format, seed = seed, initializer_range = initializer,
        bos_token_id = optional_token_id(config.bos_token_id, "GPT-J bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "GPT-J eos_token_id"),
        pad_token_id = optional_token_id(config.pad_token_id, "GPT-J pad_token_id"),
        architectures = architectures,
    }
end

function gptj.new(config, device)
    assert(type(config) == "table", "GPT-J config must be a table")
    assert(config.model_type == nil or config.model_type == "gptj", "expected a gptj config")
    local vocab = positive_integer(config.vocab_size, "GPT-J vocab_size")
    local width = positive_integer(config.hidden_size, "GPT-J hidden_size")
    local heads = positive_integer(config.num_attention_heads, "GPT-J num_attention_heads")
    local layer_count = positive_integer(config.num_hidden_layers, "GPT-J num_hidden_layers")
    local intermediate = positive_integer(config.intermediate_size, "GPT-J intermediate_size")
    local maximum = positive_integer(config.max_position_embeddings, "GPT-J max_position_embeddings")
    local context = positive_integer(config.context or maximum, "GPT-J context")
    assert(context <= maximum, "GPT-J context cannot exceed max_position_embeddings")
    assert(width % heads == 0, "GPT-J hidden_size must be divisible by num_attention_heads")
    local head_dim = width / heads
    local rotary_dim = config.rotary_dim == nil and math.min(64, head_dim)
        or positive_integer(config.rotary_dim, "GPT-J rotary_dim")
    assert(rotary_dim <= head_dim and rotary_dim % 2 == 0,
        "GPT-J rotary_dim must be an even integer no larger than the attention head width")
    local activation = activation_name(config.activation_function)
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-J dtype must be float32, float64, or bfloat16")
    local seed = config.seed == nil and 100 or config.seed
    local act = activation_module(activation)
    local tie = config.tie_word_embeddings == true

    local embed = nn.Embedding(vocab, width, { seed = seed + 1, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, layer_count do
        local function layer_forward(self, hidden, rotary, cache, attention_mask)
            local shape = hidden:shape()
            local batch, time = shape[1], shape[2]
            local residual = hidden
            local normed = self.ln_1(hidden)
            local query = self.q_proj(normed):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(normed):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(normed):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local rope_options = { tables = rotary, dims = rotary_dim, layout = "interleaved" }
            query = nn.rope(query, rope_options)
            key = nn.rope(key, rope_options)
            local attention_options = { causal = true, cache = cache }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            local attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            if attended:dtype() ~= hidden:dtype() then attended = attended:cast(hidden:dtype()) end
            attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, width })
            attended = self.o_proj(attended)
            local feed_forward = self.fc2(self.activate(self.fc1(normed)))
            return residual + attended + feed_forward
        end
        local layer = Module(layer_forward)
        layer:register_module("ln_1", nn.LayerNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("q_proj", nn.Linear(width, width, { seed = seed + 10 + index, device = device,
            bias = false, dtype = format }))
        layer:register_module("k_proj", nn.Linear(width, width, { seed = seed + 20 + index, device = device,
            bias = false, dtype = format }))
        layer:register_module("v_proj", nn.Linear(width, width, { seed = seed + 30 + index, device = device,
            bias = false, dtype = format }))
        layer:register_module("o_proj", nn.Linear(width, width, { seed = seed + 40 + index, device = device,
            bias = false, dtype = format }))
        layer:register_module("fc1", nn.Linear(width, intermediate, { seed = seed + 50 + index, device = device,
            bias = true, dtype = format }))
        layer:register_module("fc2", nn.Linear(intermediate, width, { seed = seed + 60 + index, device = device,
            bias = true, dtype = format }))
        layer.activate = act
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local model = nn.Module(function(self, ids, options)
        local shape = ids:shape()
        assert(#shape == 2 and shape[1] > 0 and shape[2] > 0, "GPT-J expects [batch, time] token IDs")
        local batch, time = shape[1], shape[2]
        local caches, attention_mask, position_ids
        if options ~= nil then
            assert(type(options) == "table", "GPT-J forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask" or key == "position_ids",
                    "unknown GPT-J forward option: " .. tostring(key))
            end
            caches, attention_mask, position_ids = options.caches, options.attention_mask, options.position_ids
            assert(attention_mask == nil or tensor.state(attention_mask) ~= nil,
                "GPT-J attention_mask must be a tensor")
            if format == "float64" and attention_mask ~= nil then
                local mask_state = tensor.state(attention_mask)
                if mask_state and mask_state.buffer.dtype == "float32" then
                    attention_mask = attention_mask:cast("float64")
                end
            end
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == layer_count,
                    "GPT-J caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "GPT-J input exceeds context")
        local rotary
        local table_dtype = format == "float64" and "float64" or "float32"
        if position_ids ~= nil then
            local position_state = tensor.state(position_ids)
            assert(position_state and position_state.buffer.device == ids:device()
                and (position_state.buffer.dtype == "int32" or position_state.buffer.dtype == "int64"),
                "GPT-J position_ids must be an int32 or int64 tensor on the input device")
            assert(#position_state.shape == 2 and position_state.shape[1] == batch
                and position_state.shape[2] == time, "GPT-J position_ids must have shape [batch, time]")
            rotary = nn.rope_tables(position_ids, { dims = rotary_dim, base = 10000,
                device = ids:device(), dtype = table_dtype })
        else
            local tables = self.rotary:slice(1, offset + 1, offset + time)
            if table_dtype ~= tensor.state(tables).buffer.dtype then tables = tables:cast(table_dtype) end
            rotary = tables
        end
        local hidden = self.embed(ids)
        for index = 1, #self.layers do
            hidden = self.layers[index](hidden, rotary, caches and caches[index] or nil, attention_mask)
        end
        return self.head(self.norm(hidden))
    end)
    model:register_module("embed", embed)
    model:register_module("layers", layers)
    local norm = nn.LayerNorm(width, { epsilon = epsilon, device = device, dtype = format })
    model:register_module("norm", norm)
    if tie then
        model:register_module("head", nn.Linear(width, vocab, { weight = embed.weight,
            seed = seed + 70, device = device, bias = true, dtype = format }))
    else
        model:register_module("head", nn.Linear(width, vocab, { seed = seed + 70, device = device,
            bias = true, dtype = format }))
    end
    local tables = nn.rope_tables(context, { dims = rotary_dim, base = 10000, device = device,
        dtype = format == "float64" and "float64" or "float32" })
    model:register_buffer("rotary", tables, { persistent = false })
    local normalized = gptj.config_from_hf({
        model_type = "gptj", vocab_size = vocab, n_positions = maximum, n_embd = width,
        n_layer = layer_count, n_head = heads, n_inner = intermediate, rotary_dim = rotary_dim,
        activation_function = activation, layer_norm_epsilon = epsilon, tie_word_embeddings = tie,
        dtype = format, seed = seed, context = context,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, architectures = config.architectures,
        initializer_range = config.initializer_range,
    })
    rawset(model, "config", normalized)
    rawset(model, "_layers", layers)
    return model
end

local function copy_parameter(target, source, label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "GPT-J checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "GPT-J checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "GPT-J checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function gptj.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a GPT-J model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "GPT-J weights must be a tensor table or Safetensors path")
    local used = {}
    local function take(key)
        used[key] = true
        return assert(tensors[key], "missing HF GPT-J tensor: " .. key)
    end
    copy_parameter(model.embed.weight, take("transformer.wte.weight"), "transformer.wte.weight")
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "transformer.h." .. index
        for _, name in ipairs({ "ln_1.weight", "ln_1.bias" }) do
            local key = prefix .. "." .. name
            copy_parameter(block.ln_1[name:match("%.(.+)$")], take(key), key)
        end
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
            local target = name == "o_proj" and "out_proj" or name
            local key = prefix .. ".attn." .. target .. ".weight"
            copy_parameter(block[name].weight, take(key), key)
        end
        for _, name in ipairs({ "fc_in.weight", "fc_in.bias", "fc_out.weight", "fc_out.bias" }) do
            local key = prefix .. ".mlp." .. name
            local module_name = name:match("^(fc_%a+)%.") == "fc_in" and "fc1" or "fc2"
            copy_parameter(block[module_name][name:match("%.(.+)$")], take(key), key)
        end
    end
    for _, name in ipairs({ "weight", "bias" }) do
        local key = "transformer.ln_f." .. name
        copy_parameter(model.norm[name], take(key), key)
    end
    if tensors["lm_head.weight"] ~= nil then
        copy_parameter(model.head.weight, take("lm_head.weight"), "lm_head.weight")
    elseif not config.tie_word_embeddings then
        error("missing HF GPT-J tensor: lm_head.weight", 0)
    end
    copy_parameter(model.head.bias, take("lm_head.bias"), "lm_head.bias")
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF GPT-J tensor: " .. tostring(key))
    end
    return model
end

function gptj.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a GPT-J model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("transformer.wte.weight", model.embed.weight)
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "transformer.h." .. index
        put(prefix .. ".ln_1.weight", block.ln_1.weight)
        put(prefix .. ".ln_1.bias", block.ln_1.bias)
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
            local target = name == "o_proj" and "out_proj" or name
            put(prefix .. ".attn." .. target .. ".weight", block[name].weight)
        end
        put(prefix .. ".mlp.fc_in.weight", block.fc1.weight)
        put(prefix .. ".mlp.fc_in.bias", block.fc1.bias)
        put(prefix .. ".mlp.fc_out.weight", block.fc2.weight)
        put(prefix .. ".mlp.fc_out.bias", block.fc2.bias)
    end
    put("transformer.ln_f.weight", model.norm.weight)
    put("transformer.ln_f.bias", model.norm.bias)
    if not config.tie_word_embeddings then put("lm_head.weight", model.head.weight) end
    put("lm_head.bias", model.head.bias)
    return tensors
end

function gptj.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-J directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-J save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown GPT-J save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a GPT-J model")
    local tensors = gptj.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "GPT-J save_pretrained weights must be a nonempty path")
    local weight_path = files.destination(directory .. "/" .. weights)
    local config_path = files.destination(directory .. "/config.json")
    assert(weight_path ~= config_path, "GPT-J weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "GPT-J output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local table = {
        model_type = "gptj", vocab_size = config.vocab_size, n_positions = config.max_position_embeddings,
        n_embd = config.hidden_size, n_layer = config.num_hidden_layers,
        n_head = config.num_attention_heads, n_inner = config.intermediate_size,
        rotary_dim = config.rotary_dim, activation_function = config.activation_function,
        layer_norm_epsilon = config.layer_norm_epsilon, tie_word_embeddings = config.tie_word_embeddings,
        context = config.context, torch_dtype = config.dtype, initializer_range = config.initializer_range,
        resid_pdrop = 0, embd_pdrop = 0, attn_pdrop = 0,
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
    assert(type(options) == "table", "GPT-J from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown GPT-J from_pretrained option: " .. tostring(key))
    end
    local config = gptj.config_from_hf(json.decode(read_file(directory .. "/config.json")))
    if options.context ~= nil then
        assert(positive_integer(options.context, "GPT-J context") <= config.max_position_embeddings,
            "GPT-J context cannot exceed n_positions")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "GPT-J dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "GPT-J weights not found in " .. directory)
    end
    local model = gptj.new(config, options.device)
    return gptj.load_hf_weights(model, directory .. "/" .. weights)
end

function gptj.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-J directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return gptj
