-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal Llama-style decoder with HuggingFace config/state-dict mapping.
local sm = require("snowmoon")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local llama = {}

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
    local file = assert(io.open(path, "rb"), "cannot read Llama file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

function llama.config_from_hf(config)
    assert(type(config) == "table", "HF Llama config must be a table")
    assert(config.model_type == "llama", "expected a llama HuggingFace config")
    assert(config.hidden_act == nil or config.hidden_act == "silu", "expected silu Llama activation")
    assert(config.attention_bias == nil or type(config.attention_bias) == "boolean",
        "Llama attention_bias must be a boolean")
    assert(config.mlp_bias == nil or type(config.mlp_bias) == "boolean",
        "Llama mlp_bias must be a boolean")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "Llama architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "Llama architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "Llama initializer_range must be positive and finite")
    local vocab = positive_integer(config.vocab_size, "Llama vocab_size")
    local width = positive_integer(config.hidden_size, "Llama hidden_size")
    local heads = positive_integer(config.num_attention_heads, "Llama num_attention_heads")
    local kv_heads = config.num_key_value_heads == nil and heads
        or positive_integer(config.num_key_value_heads, "Llama num_key_value_heads")
    assert(heads % kv_heads == 0, "Llama num_attention_heads must be divisible by num_key_value_heads")
    local head_dim = config.head_dim == nil and width / heads or positive_integer(config.head_dim, "Llama head_dim")
    assert(width % heads == 0 and head_dim == math.floor(head_dim), "Llama hidden_size must divide by num_attention_heads")
    local intermediate = positive_integer(config.intermediate_size, "Llama intermediate_size")
    local layers = positive_integer(config.num_hidden_layers, "Llama num_hidden_layers")
    local max_positions = positive_integer(config.max_position_embeddings, "Llama max_position_embeddings")
    local epsilon = config.rms_norm_eps == nil and 1e-5 or config.rms_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "Llama rms_norm_eps must be positive and finite")
    local theta = config.rope_theta == nil and 10000 or config.rope_theta
    assert(type(theta) == "number" and theta >= 1 and theta < math.huge, "Llama rope_theta must be finite and at least 1")
    assert(config.tie_word_embeddings == nil or type(config.tie_word_embeddings) == "boolean",
        "Llama tie_word_embeddings must be a boolean")
    assert(config.context == nil or positive_integer(config.context, "Llama context") <= max_positions,
        "Llama context cannot exceed max_position_embeddings")
    local bos_id = optional_token_id(config.bos_token_id, "Llama bos_token_id")
    local eos_id = optional_token_id(config.eos_token_id, "Llama eos_token_id")
    local pad_id = optional_token_id(config.pad_token_id, "Llama pad_token_id")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "bfloat16", "Llama dtype must be float32 or bfloat16")
    local rope_scaling_factor = 1
    if config.rope_scaling ~= nil and config.rope_scaling ~= json.null then
        local scaling = config.rope_scaling
        assert(type(scaling) == "table", "Llama rope_scaling must be an object")
        for key in pairs(scaling) do
            assert(key == "type" or key == "factor", "unknown Llama rope_scaling field: " .. tostring(key))
        end
        assert(scaling.type == "linear", "Llama rope_scaling type is unsupported")
        assert(type(scaling.factor) == "number" and scaling.factor >= 1 and scaling.factor < math.huge,
            "Llama rope_scaling factor must be finite and at least 1")
        rope_scaling_factor = scaling.factor
    end
    return {
        vocab_size = vocab, hidden_size = width, num_attention_heads = heads,
        num_key_value_heads = kv_heads, head_dim = head_dim, intermediate_size = intermediate,
        num_hidden_layers = layers, max_position_embeddings = max_positions,
        rms_norm_eps = epsilon, rope_theta = theta,
        tie_word_embeddings = config.tie_word_embeddings == true,
        attention_bias = config.attention_bias == true,
        mlp_bias = config.mlp_bias == true,
        rope_scaling_factor = rope_scaling_factor,
        dtype = format,
        architectures = architectures, initializer_range = initializer_range,
        bos_token_id = bos_id, eos_token_id = eos_id, pad_token_id = pad_id,
        context = config.context or max_positions, seed = config.seed,
    }
end

function llama.new(config, device)
    assert(type(config) == "table", "Llama config must be a table")
    local vocabulary = positive_integer(config.vocab_size, "Llama vocab_size")
    local width = positive_integer(config.hidden_size, "Llama hidden_size")
    local heads = positive_integer(config.num_attention_heads, "Llama num_attention_heads")
    local kv_heads = positive_integer(config.num_key_value_heads or heads, "Llama num_key_value_heads")
    local head_dim = positive_integer(config.head_dim or width / heads, "Llama head_dim")
    local intermediate = positive_integer(config.intermediate_size, "Llama intermediate_size")
    local depth = positive_integer(config.num_hidden_layers, "Llama num_hidden_layers")
    local context = positive_integer(config.context or config.max_position_embeddings, "Llama context")
    local maximum = positive_integer(config.max_position_embeddings or context, "Llama max_position_embeddings")
    assert(context <= maximum, "Llama context cannot exceed max_position_embeddings")
    assert(heads % kv_heads == 0, "Llama num_attention_heads must be divisible by num_key_value_heads")
    local epsilon = config.rms_norm_eps == nil and 1e-5 or config.rms_norm_eps
    local theta = config.rope_theta == nil and 10000 or config.rope_theta
    local seed = config.seed == nil and 100 or config.seed
    local attention_bias = config.attention_bias == true
    local mlp_bias = config.mlp_bias == true
    local rope_scaling_factor = config.rope_scaling_factor or 1
    assert(type(rope_scaling_factor) == "number" and rope_scaling_factor >= 1
        and rope_scaling_factor < math.huge, "Llama rope_scaling factor must be finite and at least 1")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "bfloat16", "Llama dtype must be float32 or bfloat16")
    local embed = nn.Embedding(vocabulary, width, { seed = seed + 1, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local function layer_forward(self, hidden, rotary, cache, attention_mask)
            if tensor.state(hidden) and hidden:dtype() == "bfloat16" then
                return layer_forward(self, hidden:cast("float32"), rotary, cache, attention_mask):cast("bfloat16")
            end
            local steps_batch, steps_time = unpack(hidden:shape())
            local norm = self.input_norm(hidden)
            local query = self.q_proj(norm):reshape({ steps_batch, steps_time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            query = nn.rope(query, rotary)
            key = nn.rope(key, rotary)
            local attention_options = { causal = true, cache = cache }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            local attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            if attended:dtype() ~= hidden:dtype() then attended = attended:cast(hidden:dtype()) end
            attended = attended:transpose(2, 3):contiguous():reshape({ steps_batch, steps_time, width })
            hidden = hidden + self.o_proj(attended)
            local post = self.post_norm(hidden)
            local gate = self.gate_proj(post)
            return hidden + self.down_proj(nn.swiglu(gate, self.up_proj(post)))
        end
        local layer = nn.Module(layer_forward)
        layer:register_module("input_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("q_proj", nn.Linear(width, heads * head_dim, { seed = seed + 10 + index, device = device, bias = attention_bias, dtype = format }))
        layer:register_module("k_proj", nn.Linear(width, kv_heads * head_dim, { seed = seed + 20 + index, device = device, bias = attention_bias, dtype = format }))
        layer:register_module("v_proj", nn.Linear(width, kv_heads * head_dim, { seed = seed + 30 + index, device = device, bias = attention_bias, dtype = format }))
        layer:register_module("o_proj", nn.Linear(width, width, { seed = seed + 40 + index, device = device, bias = attention_bias, dtype = format }))
        layer:register_module("post_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("gate_proj", nn.Linear(width, intermediate, { seed = seed + 50 + index, device = device, bias = mlp_bias, dtype = format }))
        layer:register_module("up_proj", nn.Linear(width, intermediate, { seed = seed + 60 + index, device = device, bias = mlp_bias, dtype = format }))
        layer:register_module("down_proj", nn.Linear(intermediate, width, { seed = seed + 70 + index, device = device, bias = mlp_bias, dtype = format }))
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local model = nn.Module(function(self, ids, options)
        local steps_batch, steps_time = unpack(ids:shape())
        assert(#ids:shape() == 2 and steps_batch > 0 and steps_time > 0,
            "Llama expects [batch, time] token IDs")
        local caches, attention_mask
        if options ~= nil then
            assert(type(options) == "table", "Llama forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask",
                    "unknown Llama forward option: " .. tostring(key))
            end
            caches, attention_mask = options.caches, options.attention_mask
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == depth,
                    "Llama caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + steps_time <= context, "Llama input exceeds context")
        local rotary = { tables = self.rotary:slice(1, offset + 1, offset + steps_time) }
        local hidden = self.embed(ids)
        for i = 1, #self.layers do
            hidden = self.layers[i](hidden, rotary, caches and caches[i] or nil, attention_mask)
        end
        return self.head(self.norm(hidden))
    end)
    model:register_module("embed", embed)
    model:register_module("layers", layers)
    model:register_module("norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
    if config.tie_word_embeddings then
        model:register_module("head", nn.Linear(width, vocabulary, { weight = embed.weight, device = device, bias = false }))
    else
        model:register_module("head", nn.Linear(width, vocabulary, { seed = seed + 80, device = device, bias = false, dtype = format }))
    end
    local rotary = nn.rope_tables(context, { dims = head_dim, base = theta,
        scaling_factor = rope_scaling_factor, device = device })
    model:register_buffer("rotary", rotary, { persistent = false })
    local normalized = llama.config_from_hf({
        model_type = "llama", vocab_size = vocabulary, hidden_size = width,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id,
        num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
        intermediate_size = intermediate, num_hidden_layers = depth,
        max_position_embeddings = maximum, rms_norm_eps = epsilon, rope_theta = theta,
        tie_word_embeddings = config.tie_word_embeddings == true, context = context,
        attention_bias = attention_bias, mlp_bias = mlp_bias,
        rope_scaling = rope_scaling_factor ~= 1 and { type = "linear", factor = rope_scaling_factor } or nil,
        dtype = format, architectures = config.architectures,
        initializer_range = config.initializer_range,
    })
    normalized.seed = seed
    rawset(model, "config", normalized)
    rawset(model, "_layers", layers)
    return model
end

local function copy_parameter(target, source, label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "bfloat16",
        "Llama checkpoint tensor must be float32 or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "Llama checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "Llama checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function llama.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a Llama model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "Llama weights must be a tensor table or Safetensors path")
    local used = {}
    local function take(key)
        used[key] = true
        return assert(tensors[key], "missing HF Llama tensor: " .. key)
    end
    copy_parameter(model.embed.weight, take("model.embed_tokens.weight"), "model.embed_tokens.weight")
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "model.layers." .. index
        copy_parameter(block.input_norm.weight, take(prefix .. ".input_layernorm.weight"),
            prefix .. ".input_layernorm.weight")
        copy_parameter(block.q_proj.weight, take(prefix .. ".self_attn.q_proj.weight"),
            prefix .. ".self_attn.q_proj.weight")
        copy_parameter(block.k_proj.weight, take(prefix .. ".self_attn.k_proj.weight"),
            prefix .. ".self_attn.k_proj.weight")
        copy_parameter(block.v_proj.weight, take(prefix .. ".self_attn.v_proj.weight"),
            prefix .. ".self_attn.v_proj.weight")
        copy_parameter(block.o_proj.weight, take(prefix .. ".self_attn.o_proj.weight"),
            prefix .. ".self_attn.o_proj.weight")
        copy_parameter(block.post_norm.weight, take(prefix .. ".post_attention_layernorm.weight"),
            prefix .. ".post_attention_layernorm.weight")
        copy_parameter(block.gate_proj.weight, take(prefix .. ".mlp.gate_proj.weight"),
            prefix .. ".mlp.gate_proj.weight")
        copy_parameter(block.up_proj.weight, take(prefix .. ".mlp.up_proj.weight"),
            prefix .. ".mlp.up_proj.weight")
        copy_parameter(block.down_proj.weight, take(prefix .. ".mlp.down_proj.weight"),
            prefix .. ".mlp.down_proj.weight")
        if config.attention_bias then
            for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
                local key = prefix .. ".self_attn." .. name .. ".bias"
                copy_parameter(block[name].bias, take(key), key)
            end
        end
        if config.mlp_bias then
            for _, name in ipairs({ "gate_proj", "up_proj", "down_proj" }) do
                local key = prefix .. ".mlp." .. name .. ".bias"
                copy_parameter(block[name].bias, take(key), key)
            end
        end
    end
    copy_parameter(model.norm.weight, take("model.norm.weight"), "model.norm.weight")
    if tensors["lm_head.weight"] ~= nil then
        copy_parameter(model.head.weight, take("lm_head.weight"), "lm_head.weight")
    elseif not config.tie_word_embeddings then
        error("missing HF Llama tensor: lm_head.weight", 0)
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF Llama tensor: " .. tostring(key))
    end
    return model
end

function llama.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a Llama model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("model.embed_tokens.weight", model.embed.weight)
    for index = 0, config.num_hidden_layers - 1 do
        local block = model._layers[index + 1]
        local prefix = "model.layers." .. index
        put(prefix .. ".input_layernorm.weight", block.input_norm.weight)
        put(prefix .. ".self_attn.q_proj.weight", block.q_proj.weight)
        put(prefix .. ".self_attn.k_proj.weight", block.k_proj.weight)
        put(prefix .. ".self_attn.v_proj.weight", block.v_proj.weight)
        put(prefix .. ".self_attn.o_proj.weight", block.o_proj.weight)
        put(prefix .. ".post_attention_layernorm.weight", block.post_norm.weight)
        put(prefix .. ".mlp.gate_proj.weight", block.gate_proj.weight)
        put(prefix .. ".mlp.up_proj.weight", block.up_proj.weight)
        put(prefix .. ".mlp.down_proj.weight", block.down_proj.weight)
        if config.attention_bias then
            for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
                put(prefix .. ".self_attn." .. name .. ".bias", block[name].bias)
            end
        end
        if config.mlp_bias then
            for _, name in ipairs({ "gate_proj", "up_proj", "down_proj" }) do
                put(prefix .. ".mlp." .. name .. ".bias", block[name].bias)
            end
        end
    end
    put("model.norm.weight", model.norm.weight)
    if not config.tie_word_embeddings then put("lm_head.weight", model.head.weight) end
    return tensors
end

function llama.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "Llama directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "Llama save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown Llama save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a Llama model")
    local tensors = llama.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    local weight_path = directory .. "/" .. weights
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    sm.checkpoint.write_tensors(weight_path, cpu_tensors, write_options)
    local config_file = assert(io.open(directory .. "/config.json", "wb"), "cannot write Llama config")
    local tie = config.tie_word_embeddings and "true" or "false"
    local attention_bias = config.attention_bias and "true" or "false"
    local mlp_bias = config.mlp_bias and "true" or "false"
    local rope_scaling = "null"
    if config.rope_scaling_factor and config.rope_scaling_factor ~= 1 then
        rope_scaling = string.format('{"type":"linear","factor":%.17g}', config.rope_scaling_factor)
    end
    local token_fields = ""
    for _, field in ipairs({ "bos_token_id", "eos_token_id", "pad_token_id" }) do
        if config[field] ~= nil then token_fields = token_fields .. string.format('"%s":%d,', field, config[field]) end
    end
    local arch_fields = ""
    if config.architectures ~= nil then
        local entries = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry:match("^[%w_%.%-]+$"),
                "Llama architecture names must be plain identifiers")
            entries[index] = '"' .. entry .. '"'
        end
        arch_fields = '"architectures":[' .. table.concat(entries, ",") .. '],'
    end
    config_file:write(string.format(
        '{"model_type":"llama","vocab_size":%d,"hidden_size":%d,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":%d,"intermediate_size":%d,"num_hidden_layers":%d,"max_position_embeddings":%d,"rms_norm_eps":%.17g,"rope_theta":%.17g,"tie_word_embeddings":%s,%s"initializer_range":%.17g,%s"attention_bias":%s,"mlp_bias":%s,"rope_scaling":%s,"torch_dtype":"%s"}',
        config.vocab_size, config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
        config.head_dim, config.intermediate_size, config.num_hidden_layers, config.max_position_embeddings,
        config.rms_norm_eps, config.rope_theta, tie, token_fields, config.initializer_range or 0.02,
        arch_fields, attention_bias, mlp_bias, rope_scaling, config.dtype or "float32"))
    config_file:close()
    return weight_path
end

function llama.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "Llama directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "Llama from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown Llama from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = llama.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "Llama context") <= config.max_position_embeddings,
            "Llama context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "bfloat16",
            "Llama dtype must be float32 or bfloat16")
        config.dtype = options.dtype
    end
    local weights = options.weights
    if weights == nil then
        for _, candidate in ipairs({ "model.safetensors", "model.safetensors.index.json",
            "engine.safetensors", "engine.safetensors.index.json" }) do
            local file = io.open(directory .. "/" .. candidate, "rb")
            if file ~= nil then file:close() weights = candidate break end
        end
        assert(weights ~= nil, "Llama weights not found in " .. directory)
    end
    local path = directory .. "/" .. weights
    local file = assert(io.open(path, "rb"), "cannot read Llama weights: " .. path)
    file:close()
    local model = llama.new(config, options.device)
    return llama.load_hf_weights(model, path)
end

return llama
