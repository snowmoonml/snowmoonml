-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal Falcon causal decoder adapter with HF config/state-dict mapping.
-- Architecture reference: transformers 4.33.2 modeling_falcon.py /
-- configuration_falcon.py.

local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local model_directory = require("snowmoon.core.model_directory")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local falcon = {}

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

local function boolean(value, default, label)
    if value == nil then return default end
    assert(type(value) == "boolean", label .. " must be a boolean")
    return value
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read Falcon file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function consistent_alias(config, primary, alias, label)
    local left, right = config[primary], config[alias]
    if left ~= nil and right ~= nil then
        assert(left == right, "Falcon " .. label .. " aliases disagree")
    end
    return positive_integer(left ~= nil and left or right, "Falcon " .. label)
end

local function normalize_rope_scaling(value)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "table", "Falcon rope_scaling must be a table")
    for key in pairs(value) do
        assert(key == "type" or key == "factor", "unknown Falcon rope_scaling field: " .. tostring(key))
    end
    assert(type(value.factor) == "number" and value.factor > 1 and value.factor < math.huge,
        "Falcon rope_scaling factor must be finite and greater than 1")
    assert(type(value.type) == "string", "Falcon rope_scaling type must be a string")
    if value.type == "dynamic" then error("Falcon rope_scaling dynamic is unsupported", 0) end
    assert(value.type == "linear", "Falcon rope_scaling type must be linear")
    return { type = "linear", factor = value.factor }
end

function falcon.config_from_hf(config)
    assert(type(config) == "table", "HF Falcon config must be a table")
    assert(config.model_type == nil or config.model_type == "falcon",
        "expected a falcon HuggingFace config")
    local vocab_size = positive_integer(config.vocab_size, "Falcon vocab_size")
    local hidden_size = consistent_alias(config, "hidden_size", "n_embed", "hidden_size")
    local layers = consistent_alias(config, "num_hidden_layers", "n_layer", "num_hidden_layers")
    local heads = consistent_alias(config, "num_attention_heads", "n_head", "num_attention_heads")
    assert(hidden_size % heads == 0, "Falcon hidden_size must be divisible by num_attention_heads")
    local head_dim = hidden_size / heads
    local configured_kv = config.num_kv_heads == nil and heads
        or positive_integer(config.num_kv_heads, "Falcon num_kv_heads")
    assert(configured_kv <= heads, "Falcon num_kv_heads cannot exceed num_attention_heads")
    local new_arch = boolean(config.new_decoder_architecture, false, "Falcon new_decoder_architecture")
    local multi_query = boolean(config.multi_query, true, "Falcon multi_query")
    local parallel = boolean(config.parallel_attn, true, "Falcon parallel_attn")
    local bias = boolean(config.bias, false, "Falcon bias")
    local alibi = boolean(config.alibi, false, "Falcon alibi")
    local kv_heads
    if new_arch then
        assert(heads % configured_kv == 0, "Falcon num_attention_heads must be divisible by num_kv_heads")
        kv_heads = configured_kv
    elseif multi_query then
        kv_heads = 1
    else
        assert(configured_kv == heads, "Falcon multi_query=false requires num_kv_heads equal to num_attention_heads")
        kv_heads = heads
    end
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "Falcon layer_norm_epsilon must be positive and finite")
    local initializer = config.initializer_range == nil and 0.02 or config.initializer_range
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "Falcon initializer_range must be positive and finite")
    local hidden_dropout = probability(config.hidden_dropout == nil and 0 or config.hidden_dropout,
        "Falcon hidden_dropout")
    local attention_dropout = probability(config.attention_dropout == nil and 0 or config.attention_dropout,
        "Falcon attention_dropout")
    local maximum = positive_integer(config.max_position_embeddings or 2048,
        "Falcon max_position_embeddings")
    local context = config.context == nil and maximum or positive_integer(config.context, "Falcon context")
    assert(context <= maximum, "Falcon context cannot exceed max_position_embeddings")
    local rope_theta = config.rope_theta == nil and 10000 or config.rope_theta
    assert(type(rope_theta) == "number" and rope_theta >= 1 and rope_theta < math.huge,
        "Falcon rope_theta must be finite and at least 1")
    local rope_scaling = normalize_rope_scaling(config.rope_scaling)
    assert(not (alibi and rope_scaling ~= nil), "Falcon rope_scaling requires rotary attention (alibi=false)")
    local use_cache = boolean(config.use_cache, true, "Falcon use_cache")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "Falcon tie_word_embeddings must be a boolean")
    local residual_post = boolean(config.apply_residual_connection_post_layernorm, false,
        "Falcon apply_residual_connection_post_layernorm")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "Falcon dtype must be float32, float64, or bfloat16")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "Falcon architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "Falcon architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        model_type = "falcon", vocab_size = vocab_size, hidden_size = hidden_size,
        num_hidden_layers = layers, num_attention_heads = heads, num_kv_heads = kv_heads,
        head_dim = head_dim, multi_query = multi_query, new_decoder_architecture = new_arch,
        parallel_attn = parallel, bias = bias, alibi = alibi, max_position_embeddings = maximum,
        context = context, layer_norm_epsilon = epsilon, initializer_range = initializer,
        hidden_dropout = hidden_dropout, attention_dropout = attention_dropout,
        rope_theta = rope_theta, rope_scaling = rope_scaling, use_cache = use_cache,
        apply_residual_connection_post_layernorm = residual_post, tie_word_embeddings = tie,
        bos_token_id = optional_token_id(config.bos_token_id, "Falcon bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "Falcon eos_token_id"),
        pad_token_id = optional_token_id(config.pad_token_id, "Falcon pad_token_id"),
        dtype = format, seed = config.seed, architectures = architectures,
    }
end

local function alibi_slopes(heads)
    local closest, power = 1, 0
    while closest * 2 <= heads do closest, power = closest * 2, power + 1 end
    local base = 2 ^ (-(2 ^ (-(power - 3))))
    local values = {}
    for index = 1, closest do values[#values + 1] = base ^ index end
    if closest ~= heads then
        local extra_base = 2 ^ (-(2 ^ (-((power + 1) - 3))))
        local remaining = math.min(closest, heads - closest)
        for index = 1, remaining do values[#values + 1] = extra_base ^ (2 * index - 1) end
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

local function copy_parameter(target, source, label, check_tied)
    assert(source ~= nil, "missing HF Falcon tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "Falcon checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "Falcon checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "Falcon checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        if check_tied then
            assert(target:eq(value):all():get(), "HF Falcon tied output weight does not match its embeddings")
        else
            target:copy_(value)
        end
    end)
end

function falcon.new(config, device)
    assert(type(config) == "table", "Falcon config must be a table")
    local vocabulary = positive_integer(config.vocab_size, "Falcon vocab_size")
    local width = positive_integer(config.hidden_size, "Falcon hidden_size")
    local heads = positive_integer(config.num_attention_heads, "Falcon num_attention_heads")
    assert(width % heads == 0, "Falcon hidden_size must be divisible by num_attention_heads")
    local head_dim = width / heads
    local new_arch = boolean(config.new_decoder_architecture, false, "Falcon new_decoder_architecture")
    local multi_query = boolean(config.multi_query, true, "Falcon multi_query")
    local parallel = boolean(config.parallel_attn, true, "Falcon parallel_attn")
    local bias = boolean(config.bias, false, "Falcon bias")
    local alibi = boolean(config.alibi, false, "Falcon alibi")
    local kv_heads
    if new_arch then
        kv_heads = positive_integer(config.num_kv_heads or heads, "Falcon num_kv_heads")
        assert(heads % kv_heads == 0, "Falcon num_attention_heads must be divisible by num_kv_heads")
    elseif multi_query then
        kv_heads = 1
    else
        kv_heads = heads
    end
    local depth = positive_integer(config.num_hidden_layers, "Falcon num_hidden_layers")
    local maximum = positive_integer(config.max_position_embeddings or 2048,
        "Falcon max_position_embeddings")
    local context = config.context == nil and maximum or positive_integer(config.context, "Falcon context")
    assert(context <= maximum, "Falcon context cannot exceed max_position_embeddings")
    local epsilon = config.layer_norm_epsilon or 1e-5
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "Falcon layer_norm_epsilon must be positive and finite")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "Falcon dtype must be float32, float64, or bfloat16")
    local hidden_dropout = probability(config.hidden_dropout == nil and 0 or config.hidden_dropout,
        "Falcon hidden_dropout")
    local attention_dropout = probability(config.attention_dropout == nil and 0 or config.attention_dropout,
        "Falcon attention_dropout")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "Falcon tie_word_embeddings must be a boolean")
    local residual_post = boolean(config.apply_residual_connection_post_layernorm, false,
        "Falcon apply_residual_connection_post_layernorm")
    local rope_theta = config.rope_theta == nil and 10000 or config.rope_theta
    assert(type(rope_theta) == "number" and rope_theta >= 1 and rope_theta < math.huge,
        "Falcon rope_theta must be finite and at least 1")
    local rope_scaling = normalize_rope_scaling(config.rope_scaling)
    assert(not (alibi and rope_scaling ~= nil), "Falcon rope_scaling requires rotary attention (alibi=false)")
    local seed = config.seed == nil and 100 or positive_integer(config.seed, "Falcon seed")
    local mask_dtype = format == "bfloat16" and "float32" or format
    local qkv_out_dim
    if new_arch then
        qkv_out_dim = (kv_heads * 2 + heads) * head_dim
    elseif multi_query then
        qkv_out_dim = width + 2 * head_dim
    else
        qkv_out_dim = 3 * width
    end

    local embed = nn.Embedding(vocabulary, width, { seed = seed + 1, device = device, dtype = format })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local function attention_forward(self, hidden, rotary, alibi_bias, cache, attention_mask)
            local shape = hidden:shape()
            local batch, time = shape[1], shape[2]
            local fused = self.query_key_value(hidden)
            local query, key, value
            if new_arch then
                local groups = heads / kv_heads
                local qkv = fused:reshape({ batch, time, kv_heads, groups + 2, head_dim })
                local q_selected = qkv:slice(4, 1, groups):contiguous()
                query = q_selected:reshape({ batch, time, heads, head_dim }):transpose(2, 3)
                key = qkv:select(4, groups + 1):contiguous():transpose(2, 3)
                value = qkv:select(4, groups + 2):contiguous():transpose(2, 3)
            elseif not multi_query then
                local qkv = fused:reshape({ batch, time, heads, 3, head_dim })
                query = qkv:select(4, 1):transpose(2, 3)
                key = qkv:select(4, 2):transpose(2, 3)
                value = qkv:select(4, 3):transpose(2, 3)
            else
                local qkv = fused:reshape({ batch, time, heads + 2, head_dim })
                query = qkv:slice(3, 1, heads):contiguous():transpose(2, 3)
                key = qkv:select(3, heads + 1):contiguous():reshape({ batch, time, 1, head_dim }):transpose(2, 3)
                value = qkv:select(3, heads + 2):contiguous():reshape({ batch, time, 1, head_dim }):transpose(2, 3)
            end
            if rotary ~= nil then
                local options = { tables = rotary }
                query = nn.rope(query, options)
                key = nn.rope(key, options)
            end
            local attention_options = { causal = true, cache = cache }
            if attention_mask ~= nil then attention_options.attention_mask = attention_mask end
            if alibi_bias ~= nil then attention_options.bias = alibi_bias end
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
            return self.dense_4h_to_h(self.act(self.dense_h_to_4h(hidden)))
        end
        local function layer_forward(self, hidden, rotary, alibi_bias, cache, attention_mask)
            local residual = hidden
            local attention_norm
            local mlp_norm
            if self.new_decoder_architecture then
                attention_norm = self.ln_attn(hidden)
                mlp_norm = self.ln_mlp(hidden)
            else
                attention_norm = self.input_layernorm(hidden)
                if self.parallel_attn then
                    mlp_norm = attention_norm
                end
            end
            local attention_output = self.attention(attention_norm, rotary, alibi_bias, cache, attention_mask)
            local mlp_input
            if self.new_decoder_architecture then
                mlp_input = mlp_norm
            elseif self.parallel_attn then
                mlp_input = attention_norm
            else
                if self._attention_dropout_probability > 0 then
                    attention_output = self.attention_dropout(attention_output)
                end
                residual = residual + attention_output
                mlp_input = self.post_attention_layernorm(residual)
            end
            local mlp_output = self.mlp(mlp_input)
            if self.new_decoder_architecture or self.parallel_attn then
                mlp_output = mlp_output + attention_output
            end
            if self._hidden_dropout_probability > 0 then
                mlp_output = self.hidden_dropout(mlp_output)
            end
            return residual + mlp_output
        end
        local layer = Module(layer_forward)
        local attention = Module(attention_forward)
        attention:register_module("query_key_value", nn.Linear(width, qkv_out_dim, {
            seed = seed + index * 20 + 1, device = device, bias = bias, dtype = format,
        }))
        attention:register_module("dense", nn.Linear(width, width, {
            seed = seed + index * 20 + 2, device = device, bias = bias, dtype = format,
        }))
        attention._attention_dropout_probability = (new_arch or parallel) and attention_dropout or 0
        if attention_dropout > 0 and (new_arch or parallel) then
            attention:register_module("attention_dropout", nn.Dropout(attention_dropout, {
                seed = seed + index * 20 + 5,
            }))
        end
        local mlp = Module(mlp_forward)
        mlp:register_module("dense_h_to_4h", nn.Linear(width, 4 * width, {
            seed = seed + index * 20 + 3, device = device, bias = bias, dtype = format,
        }))
        mlp:register_module("dense_4h_to_h", nn.Linear(4 * width, width, {
            seed = seed + index * 20 + 4, device = device, bias = bias, dtype = format,
        }))
        mlp:register_module("act", nn.GELU("none"))
        if new_arch then
            layer:register_module("ln_attn", nn.LayerNorm(width, {
                epsilon = epsilon, device = device, dtype = format,
            }))
            layer:register_module("ln_mlp", nn.LayerNorm(width, {
                epsilon = epsilon, device = device, dtype = format,
            }))
        else
            layer:register_module("input_layernorm", nn.LayerNorm(width, {
                epsilon = epsilon, device = device, dtype = format,
            }))
            if not parallel then
                layer:register_module("post_attention_layernorm", nn.LayerNorm(width, {
                    epsilon = epsilon, device = device, dtype = format,
                }))
            end
        end
        layer:register_module("attention", attention)
        layer:register_module("mlp", mlp)
        layer.new_decoder_architecture = new_arch
        layer.parallel_attn = parallel
        layer._hidden_dropout_probability = hidden_dropout
        layer._attention_dropout_probability = attention_dropout
        if hidden_dropout > 0 then
            layer:register_module("hidden_dropout", nn.Dropout(hidden_dropout, {
                seed = seed + index * 20 + 6,
            }))
        end
        if attention_dropout > 0 and not new_arch and not parallel then
            layer:register_module("attention_dropout", nn.Dropout(attention_dropout, {
                seed = seed + index * 20 + 7,
            }))
        end
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end

    local model = Module(function(self, ids, options)
        local shape = ids:shape()
        assert(#shape == 2 and shape[1] > 0 and shape[2] > 0,
            "Falcon expects [batch, time] token IDs")
        local batch, time = shape[1], shape[2]
        assert(tensor.state(ids).buffer.device == self.word_embeddings.weight:device(),
            "Falcon input IDs must be on the model device")
        local caches, attention_mask
        if options ~= nil then
            assert(type(options) == "table", "Falcon forward options must be a table")
            for key in pairs(options) do
                assert(key == "caches" or key == "attention_mask",
                    "unknown Falcon forward option: " .. tostring(key))
            end
            caches, attention_mask = options.caches, options.attention_mask
            if caches ~= nil then
                assert(type(caches) == "table" and #caches == depth,
                    "Falcon caches must provide one KVCache per layer")
            end
        end
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "Falcon input exceeds context")
        local key_length = offset + time
        local normalized_mask
        if attention_mask ~= nil then
            normalized_mask = normalize_attention_mask(attention_mask, batch, time, offset,
                ids:device(), mask_dtype, "Falcon attention_mask")
        end
        local mask
        if normalized_mask ~= nil then
            mask = normalized_mask:unsqueeze(2):expand({ batch, time, key_length })
        end
        local rotary, alibi_bias
        if alibi then
            local positions
            if normalized_mask ~= nil then
                local valid = normalized_mask:eq(0):cast(mask_dtype)
                positions = (valid:cumsum(2) - 1) * valid
            else
                positions = self.alibi_positions:slice(1, 1, key_length):reshape({ 1, key_length })
            end
            alibi_bias = positions:unsqueeze(2) * self.alibi_slopes:reshape({ 1, heads, 1 })
            if alibi_bias:dtype() ~= mask_dtype then alibi_bias = alibi_bias:cast(mask_dtype) end
            alibi_bias = alibi_bias * (1 / math.sqrt(head_dim))
            alibi_bias = alibi_bias:unsqueeze(3)
        else
            local table_dtype = format == "float64" and "float64" or "float32"
            local tables = self.rotary:slice(1, offset + 1, offset + time)
            if tensor.state(tables).buffer.dtype ~= table_dtype then tables = tables:cast(table_dtype) end
            rotary = tables
        end
        local hidden = self.word_embeddings(ids)
        for index = 1, depth do
            hidden = self.layers[index](hidden, rotary, alibi_bias, caches and caches[index] or nil, mask)
        end
        hidden = self.ln_f(hidden)
        return self.lm_head(hidden)
    end)
    model:register_module("word_embeddings", embed)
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
    if not alibi then
        local table_dtype = format == "float64" and "float64" or "float32"
        local table_options = { dims = head_dim, base = rope_theta, device = device, dtype = table_dtype }
        if rope_scaling ~= nil then table_options.scaling = rope_scaling end
        model:register_buffer("rotary", nn.rope_tables(context, table_options), { persistent = false })
    else
        local slopes = sm.tensor(alibi_slopes(heads), { heads }, { device = device, dtype = "float32" })
        slopes = slopes:cast("bfloat16")
        if mask_dtype ~= "bfloat16" and slopes:dtype() ~= mask_dtype then slopes = slopes:cast(mask_dtype) end
        model:register_buffer("alibi_slopes", slopes, { persistent = false })
        model:register_buffer("alibi_positions", sm.arange(0, context, 1, {
            device = device, dtype = mask_dtype,
        }), { persistent = false })
    end
    local normalized = falcon.config_from_hf({
        model_type = "falcon", vocab_size = vocabulary, hidden_size = width,
        num_hidden_layers = depth, num_attention_heads = heads, num_kv_heads = kv_heads,
        new_decoder_architecture = new_arch, multi_query = multi_query, parallel_attn = parallel,
        bias = bias, alibi = alibi, layer_norm_epsilon = epsilon,
        initializer_range = config.initializer_range == nil and 0.02 or config.initializer_range,
        hidden_dropout = hidden_dropout, attention_dropout = attention_dropout,
        max_position_embeddings = maximum, context = context, rope_theta = rope_theta,
        rope_scaling = rope_scaling, use_cache = config.use_cache, tie_word_embeddings = tie,
        apply_residual_connection_post_layernorm = residual_post,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, dtype = format, seed = seed,
        architectures = config.architectures,
    })
    rawset(model, "config", normalized)
    rawset(model, "context", context)
    rawset(model, "_layers", layers)
    return model
end

function falcon.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a Falcon model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    local prefix = "transformer."
    put(prefix .. "word_embeddings.weight", model.word_embeddings.weight)
    put(prefix .. "ln_f.weight", model.ln_f.weight)
    put(prefix .. "ln_f.bias", model.ln_f.bias)
    if not config.tie_word_embeddings then put("lm_head.weight", model.lm_head.weight) end
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local base = prefix .. "h." .. (index - 1) .. "."
        local norm_names
        if config.new_decoder_architecture then
            norm_names = { "ln_attn", "ln_mlp" }
        elseif config.parallel_attn then
            norm_names = { "input_layernorm" }
        else
            norm_names = { "input_layernorm", "post_attention_layernorm" }
        end
        for _, name in ipairs(norm_names) do
            put(base .. name .. ".weight", layer[name].weight)
            put(base .. name .. ".bias", layer[name].bias)
        end
        local attention = layer.attention
        put(base .. "self_attention.query_key_value.weight", attention.query_key_value.weight)
        if config.bias then put(base .. "self_attention.query_key_value.bias", attention.query_key_value.bias) end
        put(base .. "self_attention.dense.weight", attention.dense.weight)
        if config.bias then put(base .. "self_attention.dense.bias", attention.dense.bias) end
        put(base .. "mlp.dense_h_to_4h.weight", layer.mlp.dense_h_to_4h.weight)
        if config.bias then put(base .. "mlp.dense_h_to_4h.bias", layer.mlp.dense_h_to_4h.bias) end
        put(base .. "mlp.dense_4h_to_h.weight", layer.mlp.dense_4h_to_h.weight)
        if config.bias then put(base .. "mlp.dense_4h_to_h.bias", layer.mlp.dense_4h_to_h.bias) end
    end
    return tensors
end

function falcon.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a Falcon model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "Falcon weights must be a tensor table or Safetensors path")
    local used = {}
    local prefixed = tensors["transformer.word_embeddings.weight"] ~= nil
        or tensors["transformer.ln_f.weight"] ~= nil
    local bare = tensors["word_embeddings.weight"] ~= nil or tensors["ln_f.weight"] ~= nil
    if prefixed and bare then error("Falcon checkpoint mixes prefixed and bare tensor names", 0) end
    local prefix
    if prefixed then prefix = "transformer." elseif bare then prefix = "" else
        error("missing HF Falcon tensor: transformer.word_embeddings.weight", 0)
    end
    local function take(key, optional)
        if tensors[key] == nil then
            assert(optional, "missing HF Falcon tensor: " .. key)
            return nil
        end
        used[key] = true
        return tensors[key]
    end
    copy_parameter(model.word_embeddings.weight, take(prefix .. "word_embeddings.weight"),
        prefix .. "word_embeddings.weight")
    copy_parameter(model.ln_f.weight, take(prefix .. "ln_f.weight"), prefix .. "ln_f.weight")
    copy_parameter(model.ln_f.bias, take(prefix .. "ln_f.bias"), prefix .. "ln_f.bias")
    local tied = config.tie_word_embeddings
    local output_key
    if tensors["lm_head.weight"] ~= nil then
        output_key = "lm_head.weight"
    elseif tensors[prefix .. "lm_head.weight"] ~= nil then
        output_key = prefix .. "lm_head.weight"
    else
        output_key = prefix .. "lm_head.weight"
    end
    local output_weight = take(output_key, tied)
    if output_weight ~= nil then
        copy_parameter(model.lm_head.weight, output_weight, output_key, tied)
    else
        sm.no_grad(function() model.lm_head.weight:copy_(model.word_embeddings.weight) end)
    end
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local base = prefix .. "h." .. (index - 1) .. "."
        local norm_names
        if config.new_decoder_architecture then
            norm_names = { "ln_attn", "ln_mlp" }
        elseif config.parallel_attn then
            norm_names = { "input_layernorm" }
        else
            norm_names = { "input_layernorm", "post_attention_layernorm" }
        end
        for _, name in ipairs(norm_names) do
            local weight_key, bias_key = base .. name .. ".weight", base .. name .. ".bias"
            copy_parameter(layer[name].weight, take(weight_key), weight_key)
            copy_parameter(layer[name].bias, take(bias_key), bias_key)
        end
        local attention = layer.attention
        local qkv_weight = base .. "self_attention.query_key_value.weight"
        local dense_weight = base .. "self_attention.dense.weight"
        copy_parameter(attention.query_key_value.weight, take(qkv_weight), qkv_weight)
        copy_parameter(attention.dense.weight, take(dense_weight), dense_weight)
        if config.bias then
            local qkv_bias = base .. "self_attention.query_key_value.bias"
            local dense_bias = base .. "self_attention.dense.bias"
            copy_parameter(attention.query_key_value.bias, take(qkv_bias), qkv_bias)
            copy_parameter(attention.dense.bias, take(dense_bias), dense_bias)
        end
        local mlp_h_in = base .. "mlp.dense_h_to_4h.weight"
        local mlp_h_out = base .. "mlp.dense_4h_to_h.weight"
        copy_parameter(layer.mlp.dense_h_to_4h.weight, take(mlp_h_in), mlp_h_in)
        copy_parameter(layer.mlp.dense_4h_to_h.weight, take(mlp_h_out), mlp_h_out)
        if config.bias then
            local mlp_h_in_bias = base .. "mlp.dense_h_to_4h.bias"
            local mlp_h_out_bias = base .. "mlp.dense_4h_to_h.bias"
            copy_parameter(layer.mlp.dense_h_to_4h.bias, take(mlp_h_in_bias), mlp_h_in_bias)
            copy_parameter(layer.mlp.dense_4h_to_h.bias, take(mlp_h_out_bias), mlp_h_out_bias)
        end
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF Falcon tensor: " .. tostring(key))
    end
    return model
end

function falcon.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "Falcon directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "Falcon save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown Falcon save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a Falcon model")
    local tensors = falcon.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "Falcon save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "Falcon weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "Falcon output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local data = {
        model_type = "falcon", architectures = config.architectures,
        vocab_size = config.vocab_size, hidden_size = config.hidden_size,
        num_hidden_layers = config.num_hidden_layers, num_attention_heads = config.num_attention_heads,
        num_kv_heads = config.num_kv_heads, layer_norm_epsilon = config.layer_norm_epsilon,
        initializer_range = config.initializer_range, hidden_dropout = config.hidden_dropout,
        attention_dropout = config.attention_dropout, new_decoder_architecture = config.new_decoder_architecture,
        multi_query = config.multi_query, parallel_attn = config.parallel_attn, bias = config.bias,
        alibi = config.alibi, max_position_embeddings = config.max_position_embeddings,
        context = config.context, rope_theta = config.rope_theta, rope_scaling = config.rope_scaling,
        use_cache = config.use_cache, tie_word_embeddings = config.tie_word_embeddings,
        apply_residual_connection_post_layernorm = config.apply_residual_connection_post_layernorm,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, torch_dtype = config.dtype, seed = config.seed,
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
    assert(type(options) == "table", "Falcon from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown Falcon from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = falcon.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "Falcon context") <= config.max_position_embeddings,
            "Falcon context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "Falcon dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "Falcon weights not found in " .. directory)
    end
    local model = falcon.new(config, options.device)
    return falcon.load_hf_weights(model, directory .. "/" .. weights)
end

function falcon.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "Falcon directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return falcon
