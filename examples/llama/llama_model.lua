-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal Llama-style decoder with HuggingFace config/state-dict mapping.
local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local rope_scaling = require("snowmoon.ops.composites.rope_scaling")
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

local function partial_rotary(value, head_dim)
    if value == nil or value == json.null then value = 1 end
    assert(type(value) == "number" and value == value and value > 0 and value <= 1
        and math.abs(value) < math.huge, "Llama partial_rotary_factor must be finite in (0, 1]")
    local width = head_dim * value
    assert(math.abs(width - math.floor(width + 0.5)) <= 1e-9,
        "Llama partial_rotary_factor must produce an even integer rotary dimension")
    width = math.floor(width + 0.5)
    assert(width >= 2 and width <= head_dim and width % 2 == 0,
        "Llama partial_rotary_factor must produce a positive even rotary dimension no larger than head_dim")
    return value, width
end

local function no_rope_schedule(config, layers)
    local raw = config.no_rope_layers
    if raw == json.null then raw = nil end
    local interval = config.no_rope_layer_interval
    if interval == json.null then interval = nil end
    if interval ~= nil then
        assert(type(interval) == "number" and interval >= 1 and interval < 2^53 and interval % 1 == 0,
            "Llama no_rope_layer_interval must be a positive exact integer")
    end
    local result = {}
    if raw ~= nil then
        assert(type(raw) == "table", "Llama no_rope_layers must be a dense array")
        local count = 0
        for key in pairs(raw) do
            assert(type(key) == "number" and key >= 1 and key <= #raw and key % 1 == 0,
                "Llama no_rope_layers must be a dense array")
            count = count + 1
        end
        assert(count == #raw, "Llama no_rope_layers must be a dense array")
        assert(#raw == layers, "Llama no_rope_layers must have one entry per layer")
        for index = 1, layers do
            local flag = raw[index]
            assert(flag == 0 or flag == 1, "Llama no_rope_layers entries must be 0 or 1")
            result[index] = flag
        end
    elseif interval ~= nil then
        for index = 1, layers do result[index] = (index % interval ~= 0) and 1 or 0 end
    else
        for index = 1, layers do result[index] = 1 end
    end
    return result, interval or 4
end

local family_fields = { llama = true, mistral = true, qwen2 = true }

local function config_family(config)
    assert(type(config) == "table", "HF Llama config must be a table")
    local kind = config.model_type
    assert(type(kind) == "string" and family_fields[kind],
        "expected a llama HuggingFace config (or mistral/qwen2 config)")
    return kind
end

local function projection_bias_for(kind, attention_bias)
    if kind == "qwen2" then return { q = true, k = true, v = true, o = false } end
    if kind == "mistral" then return { q = false, k = false, v = false, o = false } end
    local flag = attention_bias == true
    return { q = flag, k = flag, v = flag, o = flag }
end

local function normalized_projection_bias(kind, config)
    local raw = config.projection_bias
    if raw == nil or raw == json.null then
        return projection_bias_for(kind, config.attention_bias)
    end
    assert(type(raw) == "table", "Llama projection_bias must be a table")
    local result = {}
    for _, name in ipairs({ "q", "k", "v", "o" }) do
        assert(type(raw[name]) == "boolean", "Llama projection_bias." .. name .. " must be a boolean")
        result[name] = raw[name]
    end
    for key in pairs(raw) do
        assert(key == "q" or key == "k" or key == "v" or key == "o",
            "unknown Llama projection_bias field: " .. tostring(key))
    end
    return result
end

local function positive_window(value, label)
    if value == nil or value == json.null then return nil end
    return positive_integer(value, label)
end

function llama.config_from_hf(config)
    local kind = config_family(config)
    assert(config.hidden_act == nil or config.hidden_act == "silu", "expected silu Llama activation")
    local attention_bias = config.attention_bias
    if attention_bias == json.null then attention_bias = nil end
    assert(attention_bias == nil or type(attention_bias) == "boolean",
        "Llama attention_bias must be a boolean")
    local mlp_bias = config.mlp_bias
    if mlp_bias == json.null then mlp_bias = nil end
    assert(mlp_bias == nil or type(mlp_bias) == "boolean", "Llama mlp_bias must be a boolean")
    if kind == "qwen2" then
        assert(mlp_bias == nil or mlp_bias == false, "Qwen2 mlp_bias must be false or absent")
        local use_sliding = config.use_sliding_window
        if use_sliding == json.null then use_sliding = nil end
        assert(use_sliding == nil or type(use_sliding) == "boolean",
            "Qwen2 use_sliding_window must be a boolean")
        assert(not use_sliding, "Qwen2 sliding-window attention is unavailable; use use_sliding_window = false")
    elseif kind == "mistral" then
        assert(attention_bias == nil or attention_bias == false,
            "Mistral attention_bias must be false or absent")
        assert(mlp_bias == nil or mlp_bias == false, "Mistral mlp_bias must be false or absent")
    end
    local sliding_window = nil
    if kind == "mistral" then
        sliding_window = positive_window(config.sliding_window, "Mistral sliding_window")
    elseif kind == "qwen2" then
        positive_window(config.sliding_window, "Qwen2 sliding_window")
    end
    local projection_bias = normalized_projection_bias(kind, config)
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
    assert(head_dim == math.floor(head_dim), "Llama hidden_size must divide by num_attention_heads when head_dim is omitted")
    local intermediate = positive_integer(config.intermediate_size, "Llama intermediate_size")
    local layers = positive_integer(config.num_hidden_layers, "Llama num_hidden_layers")
    local max_positions = positive_integer(config.max_position_embeddings, "Llama max_position_embeddings")
    local epsilon = config.rms_norm_eps == nil and (kind == "llama" and 1e-5 or 1e-6) or config.rms_norm_eps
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
    assert(format == "float32" or format == "float64" or format == "bfloat16",
            "Llama dtype must be float32 or bfloat16 or float64")
    local partial_rotary_factor = partial_rotary(config.partial_rotary_factor, head_dim)
    local raw_scaling = config.rope_scaling
    if raw_scaling == json.null then raw_scaling = nil end
    local scaling = rope_scaling.normalize(raw_scaling, "Llama rope_scaling", max_positions)
    local rope_scaling_factor = scaling and scaling.type == "linear" and scaling.factor or 1
    local no_rope_layers, no_rope_layer_interval = no_rope_schedule(config, layers)
    return {
        vocab_size = vocab, hidden_size = width, num_attention_heads = heads,
        num_key_value_heads = kv_heads, head_dim = head_dim, intermediate_size = intermediate,
        num_hidden_layers = layers, max_position_embeddings = max_positions,
        rms_norm_eps = epsilon, rope_theta = theta,
        model_type = kind,
        projection_bias = projection_bias,
        sliding_window = sliding_window,
        tie_word_embeddings = config.tie_word_embeddings == true,
        attention_bias = attention_bias == true,
        mlp_bias = mlp_bias == true,
        rope_scaling = scaling,
        rope_scaling_factor = rope_scaling_factor,
        partial_rotary_factor = partial_rotary_factor,
        no_rope_layers = no_rope_layers,
        no_rope_layer_interval = no_rope_layer_interval,
        dtype = format,
        architectures = architectures, initializer_range = initializer_range,
        bos_token_id = bos_id, eos_token_id = eos_id, pad_token_id = pad_id,
        context = config.context or max_positions, seed = config.seed,
    }
end

function llama.new(config, device)
    assert(type(config) == "table", "Llama config must be a table")
    local kind = config.model_type or "llama"
    assert(type(kind) == "string" and family_fields[kind],
        "expected a llama HuggingFace config (or mistral/qwen2 config)")
    local projection_bias = normalized_projection_bias(kind, config)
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
    local epsilon = config.rms_norm_eps == nil and (kind == "llama" and 1e-5 or 1e-6) or config.rms_norm_eps
    local theta = config.rope_theta == nil and 10000 or config.rope_theta
    local seed = config.seed == nil and 100 or config.seed
    local attention_bias = config.attention_bias == true
    local mlp_bias = config.mlp_bias == true
    local sliding_window = kind == "mistral" and positive_window(config.sliding_window, "Mistral sliding_window") or nil
    local partial_rotary_factor, rotary_width = partial_rotary(config.partial_rotary_factor, head_dim)
    local raw_scaling = config.rope_scaling
    if raw_scaling == json.null then raw_scaling = nil end
    if raw_scaling == nil and config.rope_scaling_factor ~= nil and config.rope_scaling_factor ~= 1 then
        raw_scaling = { type = "linear", factor = config.rope_scaling_factor }
    end
    local scaling = rope_scaling.normalize(raw_scaling, "Llama rope_scaling", maximum)
    local no_rope_layers, no_rope_layer_interval = no_rope_schedule(config, depth)
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
            "Llama dtype must be float32 or bfloat16 or float64")
    local embed = nn.Embedding(vocabulary, width, { seed = seed + 1, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local function layer_forward(self, hidden, rotary, cache, attention_mask, context_parallel, document_ids)
            if tensor.state(hidden) and hidden:dtype() == "bfloat16" then
                return layer_forward(self, hidden:cast("float32"), rotary, cache, attention_mask,
                    context_parallel, document_ids):cast("bfloat16")
            end
            local steps_batch, steps_time = unpack(hidden:shape())
            local norm = self.input_norm(hidden)
            local query = self.q_proj(norm):reshape({ steps_batch, steps_time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            if rawget(self, "use_rope") then
                query = nn.rope(query, rotary)
                key = nn.rope(key, rotary)
            end
            local attended
            if context_parallel then
                local attention_options = { causal = true }
                if sliding_window ~= nil and steps_time * context_parallel:size() > sliding_window then
                    attention_options.window_size = sliding_window
                end
                if document_ids ~= nil then attention_options.document_ids = document_ids end
                if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
                attended = context_parallel:attention(query, key, value, attention_options)
            else
                local attention_options = { causal = true, cache = cache }
                if sliding_window ~= nil and (steps_time + (cache and cache:length() or 0) > sliding_window
                    or (cache and cache:window_size() ~= nil)) then
                    attention_options.window_size = sliding_window
                end
                if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
                attended = nn.scaled_dot_product_attention(query, key, value, attention_options)
            end
            if attended:dtype() ~= hidden:dtype() then attended = attended:cast(hidden:dtype()) end
            attended = attended:transpose(2, 3):contiguous():reshape({ steps_batch, steps_time, heads * head_dim })
            hidden = hidden + self.o_proj(attended)
            local post = self.post_norm(hidden)
            local gate = self.gate_proj(post)
            return hidden + self.down_proj(nn.swiglu(gate, self.up_proj(post)))
        end
        local layer = nn.Module(layer_forward)
        rawset(layer, "use_rope", no_rope_layers[index] == 1)
        layer:register_module("input_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("q_proj", nn.Linear(width, heads * head_dim, { seed = seed + 10 + index, device = device, bias = projection_bias.q, dtype = format }))
        layer:register_module("k_proj", nn.Linear(width, kv_heads * head_dim, { seed = seed + 20 + index, device = device, bias = projection_bias.k, dtype = format }))
        layer:register_module("v_proj", nn.Linear(width, kv_heads * head_dim, { seed = seed + 30 + index, device = device, bias = projection_bias.v, dtype = format }))
        layer:register_module("o_proj", nn.Linear(heads * head_dim, width, { seed = seed + 40 + index, device = device, bias = projection_bias.o, dtype = format }))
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
        local caches, attention_mask, position_ids, context_parallel, document_ids
        local cp_partition = "contiguous"
        if options ~= nil then
            assert(type(options) == "table", "Llama forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask" or key == "position_ids"
                    or key == "context_parallel" or key == "document_ids",
                    "unknown Llama forward option: " .. tostring(key))
            end
            caches, attention_mask, position_ids, context_parallel, document_ids =
                options.caches, options.attention_mask, options.position_ids, options.context_parallel,
                options.document_ids
            if format == "float64" and attention_mask ~= nil then
                local mask_state = tensor.state(attention_mask)
                if mask_state and mask_state.buffer.dtype == "float32" then
                    attention_mask = attention_mask:cast("float64")
                end
            end
            assert(document_ids == nil or context_parallel ~= nil,
                "Llama document_ids requires context_parallel")
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == depth,
                    "Llama caches must provide one KVCache per layer")
            end
            if context_parallel ~= nil then
                assert(type(context_parallel) == "table" and type(context_parallel.attention) == "function"
                    and type(context_parallel.rank) == "function" and type(context_parallel.size) == "function"
                    and (context_parallel.partition == nil
                        or type(context_parallel.partition) == "function"),
                    "Llama context_parallel must be a context parallel object")
                assert(caches == nil, "Llama context_parallel cannot be combined with caches")
                if type(context_parallel.partition) == "function" then
                    cp_partition = context_parallel:partition()
                end
            end
        end
        local offset = caches and caches[1]:length() or 0
        if context_parallel then
            if cp_partition == "zigzag" then
                assert(steps_time >= 2 and steps_time % 2 == 0,
                    "Llama context parallel zigzag requires an even local time dimension")
                offset = 0
            else
                offset = context_parallel:rank() * steps_time
            end
            assert(steps_time * context_parallel:size() <= context, "Llama input exceeds context")
        else
            assert(offset + steps_time <= context, "Llama input exceeds context")
        end
        if document_ids ~= nil then
            local document_state = tensor.state(document_ids)
            assert(document_state and document_state.buffer.device == ids:device()
                and (document_state.buffer.dtype == "int32" or document_state.buffer.dtype == "int64"),
                "Llama document_ids must be an int32 or int64 tensor on the input device")
            assert(#document_state.shape == 2 and document_state.shape[1] == steps_batch
                and document_state.shape[2] == steps_time,
                "Llama document_ids must have shape [batch, time]")
        end
        local rotary
        if position_ids ~= nil then
            local position_state = tensor.state(position_ids)
            assert(position_state and position_state.buffer.device == ids:device()
                and (position_state.buffer.dtype == "int32" or position_state.buffer.dtype == "int64"),
                "Llama position_ids must be an int32 or int64 tensor on the input device")
            assert(#position_state.shape == 2 and position_state.shape[1] == steps_batch
                and position_state.shape[2] == steps_time, "Llama position_ids must have shape [batch, time]")
            local table_options = { dims = rotary_width, base = theta, device = ids:device(),
                dtype = format == "float64" and "float64" or "float32" }
            if scaling ~= nil then table_options.scaling = scaling end
            rotary = { tables = nn.rope_tables(position_ids, table_options) }
        elseif cp_partition == "zigzag" then
            local rank, size = context_parallel:rank(), context_parallel:size()
            local chunk = steps_time / 2
            local positions = {}
            for row = 1, steps_batch do
                for index = 1, chunk do positions[#positions + 1] = rank * chunk + index end
                local high = (2 * size - 1 - rank) * chunk + 1
                for index = 1, chunk do positions[#positions + 1] = high + index - 1 end
            end
            local local_position_ids = tensor.new_indices(positions, { steps_batch, steps_time },
                { device = ids:device(), dtype = "int64" })
            local table_options = { dims = rotary_width, base = theta, device = ids:device(),
                dtype = format == "float64" and "float64" or "float32" }
            if scaling ~= nil then table_options.scaling = scaling end
            rotary = { tables = nn.rope_tables(local_position_ids, table_options) }
        else
            rotary = { tables = self.rotary:slice(1, offset + 1, offset + steps_time) }
        end
        local hidden = self.embed(ids)
        for i = 1, #self.layers do
            hidden = self.layers[i](hidden, rotary, caches and caches[i] or nil, attention_mask,
                context_parallel, document_ids)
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
    local table_options = { dims = rotary_width, base = theta, device = device,
        dtype = format == "float64" and "float64" or "float32" }
    if scaling ~= nil then table_options.scaling = scaling end
    local rotary = nn.rope_tables(context, table_options)
    model:register_buffer("rotary", rotary, { persistent = false })
    local normalized = llama.config_from_hf({
        model_type = kind, vocab_size = vocabulary, hidden_size = width,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id,
        num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
        intermediate_size = intermediate, num_hidden_layers = depth,
        max_position_embeddings = maximum, rms_norm_eps = epsilon, rope_theta = theta,
        tie_word_embeddings = config.tie_word_embeddings == true, context = context,
        attention_bias = attention_bias, mlp_bias = mlp_bias, sliding_window = sliding_window,
        rope_scaling = scaling, partial_rotary_factor = partial_rotary_factor,
        no_rope_layers = no_rope_layers, no_rope_layer_interval = no_rope_layer_interval,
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
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "Llama checkpoint tensor must be float32, float64, or bfloat16: " .. label)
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
        local bias = config.projection_bias or projection_bias_for(config.model_type or "llama", config.attention_bias)
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
            if bias[name:sub(1, 1)] then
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
        local bias = config.projection_bias or projection_bias_for(config.model_type or "llama", config.attention_bias)
        for _, name in ipairs({ "q_proj", "k_proj", "v_proj", "o_proj" }) do
            if bias[name:sub(1, 1)] then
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
    assert(type(weights) == "string" and weights ~= "", "Llama save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(not files.is_directory(config_path), "Llama output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local kind = config.model_type or "llama"
    assert(type(kind) == "string" and family_fields[kind], "unsupported Llama model_type: " .. tostring(kind))
    local tie = config.tie_word_embeddings and "true" or "false"
    local extra_fields = ""
    if kind == "llama" then
        local attention_bias = config.attention_bias and "true" or "false"
        local mlp_bias = config.mlp_bias and "true" or "false"
        extra_fields = '"attention_bias":' .. attention_bias .. ',"mlp_bias":' .. mlp_bias .. ','
    elseif kind == "mistral" and config.sliding_window ~= nil then
        extra_fields = string.format('"sliding_window":%d,', config.sliding_window)
    end
    local function number_text(value) return string.format("%.17g", value) end
    local function scaling_text(value)
        if value == nil then return "null" end
        local parts = {
            string.format('"type":"%s"', value.type),
            '"factor":' .. number_text(value.factor),
        }
        if value.type == "yarn" then
            parts[#parts + 1] = '"original_max_position_embeddings":' .. value.original_max_position_embeddings
            if value.attention_factor ~= nil then
                parts[#parts + 1] = '"attention_factor":' .. number_text(value.attention_factor)
            end
            if value.beta_fast ~= nil then parts[#parts + 1] = '"beta_fast":' .. number_text(value.beta_fast) end
            if value.beta_slow ~= nil then parts[#parts + 1] = '"beta_slow":' .. number_text(value.beta_slow) end
            if value.truncate ~= nil then
                parts[#parts + 1] = '"truncate":' .. (value.truncate and "true" or "false")
            end
            if value.mscale ~= nil then parts[#parts + 1] = '"mscale":' .. number_text(value.mscale) end
            if value.mscale_all_dim ~= nil then
                parts[#parts + 1] = '"mscale_all_dim":' .. number_text(value.mscale_all_dim)
            end
        end
        return "{" .. table.concat(parts, ",") .. "}"
    end
    local rope_scaling = scaling_text(config.rope_scaling)
    if config.rope_scaling == nil and config.rope_scaling_factor and config.rope_scaling_factor ~= 1 then
        rope_scaling = string.format('{"type":"linear","factor":%.17g}', config.rope_scaling_factor)
    end
    local partial_field = ""
    if config.partial_rotary_factor ~= nil and config.partial_rotary_factor ~= 1 then
        partial_field = string.format('"partial_rotary_factor":%.17g,', config.partial_rotary_factor)
    end
    local no_rope_field = ""
    if config.no_rope_layers ~= nil then
        local has_no_rope = false
        for _, flag in ipairs(config.no_rope_layers) do
            if flag == 0 then has_no_rope = true end
        end
        if has_no_rope then
            local entries = {}
            for index, flag in ipairs(config.no_rope_layers) do entries[index] = tostring(flag) end
            no_rope_field = '"no_rope_layers":[' .. table.concat(entries, ",") .. '],'
            if config.no_rope_layer_interval ~= nil then
                no_rope_field = no_rope_field
                    .. string.format('"no_rope_layer_interval":%d,', config.no_rope_layer_interval)
            end
        end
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
    local config_content = string.format(
        '{"model_type":"%s","vocab_size":%d,"hidden_size":%d,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":%d,"intermediate_size":%d,"num_hidden_layers":%d,"max_position_embeddings":%d,"context":%d,"rms_norm_eps":%.17g,"rope_theta":%.17g,%s%s%s"tie_word_embeddings":%s,%s"initializer_range":%.17g,%s"rope_scaling":%s,"torch_dtype":"%s"}',
        kind, config.vocab_size, config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
        config.head_dim, config.intermediate_size, config.num_hidden_layers, config.max_position_embeddings,
        config.context or config.max_position_embeddings, config.rms_norm_eps, config.rope_theta,
        partial_field, no_rope_field, extra_fields, tie, token_fields,
        config.initializer_range or 0.02, arch_fields, rope_scaling,
        config.dtype or "float32")
    model_directory.publish(directory, options.overwrite == true,
        function(staging)
            local staged_config = staging .. "/config.json"
            local staged_weight = model_directory.weight_output(staging, weights, options.overwrite == true)
            files.atomic_write(staged_config, function(file)
                assert(file:write(config_content))
                assert(file:flush())
                sm.checkpoint.write_tensors(staged_weight, cpu_tensors, write_options)
            end, options.overwrite == true, true)
        end)
    return weight_path
end

local function load_pretrained(directory, options)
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
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "Llama dtype must be float32 or bfloat16 or float64")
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

function llama.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "Llama directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return llama
