-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal T5 encoder-decoder adapter with HuggingFace config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_t5.py / configuration_t5.py.

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local op = require("snowmoon.ops.registry").call
local softmax = require("snowmoon.ops.composites.softmax").softmax
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local tensor = require("snowmoon.core.tensor")

local t5 = {}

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

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read T5 file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function activation_for(name)
    if name == "relu" then return nn.relu end
    if name == "gelu" then return function(value) return nn.gelu(value, "none") end end
    if name == "gelu_new" then return function(value) return nn.gelu(value) end end
    if name == "silu" then return nn.silu end
    if name == "tanh" then return nn.tanh end
    error("unsupported T5 feed_forward_proj activation: " .. tostring(name), 2)
end

local function config_value(config, ...)
    for _, key in ipairs({ ... }) do
        local value = config[key]
        if value ~= nil and value ~= json.null then return value end
    end
end

local function parse_feed_forward(value)
    if value == nil or value == json.null then return "relu", false, "relu" end
    assert(type(value) == "string" and value ~= "", "T5 feed_forward_proj must be a nonempty string")
    if value:sub(1, 6) == "gated-" then
        local act = value:sub(7)
        assert(act == "gelu" or act == "relu" or act == "silu" or act == "gelu_new" or act == "tanh",
            "T5 feed_forward_proj has unsupported activation: " .. act)
        return value, true, act
    end
    assert(value == "relu" or value == "gelu" or value == "silu" or value == "gelu_new" or value == "tanh",
        "T5 feed_forward_proj must be relu, gelu, gated-gelu, or a supported activation")
    return value, false, value
end

function t5.config_from_hf(config)
    assert(type(config) == "table", "HF T5 config must be a table")
    assert(config.model_type == nil or config.model_type == "t5", "expected a t5 HuggingFace config")
    assert(config.is_encoder_decoder == nil or config.is_encoder_decoder == true,
        "T5 adapter requires an encoder-decoder config")
    local feed_forward_proj, gated, dense_act = parse_feed_forward(config.feed_forward_proj)
    if config.is_gated_act == true then gated = true end
    if config.dense_act_fn ~= nil and config.dense_act_fn ~= json.null then
        dense_act = config.dense_act_fn
    end
    local vocab_size = positive_integer(config_value(config, "vocab_size") or 32128, "T5 vocab_size")
    local d_model = positive_integer(config_value(config, "d_model", "hidden_size") or 512, "T5 d_model")
    local d_kv = positive_integer(config_value(config, "d_kv") or 64, "T5 d_kv")
    local d_ff = positive_integer(config_value(config, "d_ff", "intermediate_size") or 2048, "T5 d_ff")
    local num_layers = positive_integer(config_value(config, "num_layers", "num_hidden_layers") or 6,
        "T5 num_layers")
    local num_decoder_layers = config_value(config, "num_decoder_layers")
    if num_decoder_layers ~= nil then num_decoder_layers = positive_integer(num_decoder_layers, "T5 num_decoder_layers")
    else num_decoder_layers = num_layers end
    local num_heads = positive_integer(config_value(config, "num_heads", "num_attention_heads") or 8,
        "T5 num_heads")
    local num_buckets = positive_integer(config_value(config, "relative_attention_num_buckets") or 32,
        "T5 relative_attention_num_buckets")
    assert(num_buckets >= 2, "T5 relative_attention_num_buckets must be at least 2")
    local max_distance = positive_integer(config_value(config, "relative_attention_max_distance") or 128,
        "T5 relative_attention_max_distance")
    assert(max_distance > math.max(1, math.floor(num_buckets / 2)),
        "T5 relative_attention_max_distance must exceed half the bucket count")
    local dropout_rate = dropout_value(config_value(config, "dropout_rate"), "T5 dropout_rate", 0.1)
    local epsilon = config_value(config, "layer_norm_epsilon", "layer_norm_eps") or 1e-6
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "T5 layer_norm_epsilon must be positive and finite")
    local initializer_factor = config_value(config, "initializer_factor") or 1
    assert(type(initializer_factor) == "number" and initializer_factor > 0 and initializer_factor < math.huge,
        "T5 initializer_factor must be positive and finite")
    local tie = config.tie_word_embeddings
    if tie == json.null then tie = nil end
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "T5 tie_word_embeddings must be a boolean")
    local max_positions = config_value(config, "max_position_embeddings", "n_positions")
    if max_positions == json.null then max_positions = nil end
    if max_positions ~= nil then max_positions = positive_integer(max_positions, "T5 max_position_embeddings") end
    local context = config.context
    if context == json.null then context = nil end
    if context == nil then context = max_positions or 512 end
    context = positive_integer(context, "T5 context")
    if max_positions ~= nil then assert(context <= max_positions, "T5 context cannot exceed max_position_embeddings") end
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "T5 dtype must be float32, float64, or bfloat16")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "T5 architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "T5 architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local pad_id = optional_token_id(config.pad_token_id, "T5 pad_token_id")
    local eos_id = optional_token_id(config.eos_token_id, "T5 eos_token_id")
    local start_id = optional_token_id(config.decoder_start_token_id, "T5 decoder_start_token_id")
    if start_id == nil then start_id = pad_id end
    return {
        model_type = "t5", vocab_size = vocab_size, d_model = d_model, d_kv = d_kv, d_ff = d_ff,
        num_layers = num_layers, num_decoder_layers = num_decoder_layers, num_heads = num_heads,
        relative_attention_num_buckets = num_buckets, relative_attention_max_distance = max_distance,
        dropout_rate = dropout_rate, layer_norm_epsilon = epsilon, initializer_factor = initializer_factor,
        feed_forward_proj = feed_forward_proj, gated = gated, dense_act_fn = dense_act,
        tie_word_embeddings = tie, context = context, max_position_embeddings = max_positions,
        pad_token_id = pad_id, eos_token_id = eos_id, decoder_start_token_id = start_id,
        dtype = format, seed = config.seed, architectures = architectures,
    }
end

local function relative_bucket(relative_position, bidirectional, num_buckets, max_distance)
    local buckets = 0
    if bidirectional then
        num_buckets = math.floor(num_buckets / 2)
        if relative_position > 0 then buckets = num_buckets end
        relative_position = math.abs(relative_position)
    else
        relative_position = -math.min(relative_position, 0)
    end
    local max_exact = math.floor(num_buckets / 2)
    if relative_position < max_exact then return buckets + relative_position end
    local value = max_exact + math.floor(math.log(relative_position / max_exact)
        / math.log(max_distance / max_exact) * (num_buckets - max_exact))
    if value > num_buckets - 1 then value = num_buckets - 1 end
    return buckets + value
end

local function build_bucket_table(context, num_buckets, max_distance, bidirectional)
    local values = {}
    for query = 0, context - 1 do
        for key = 0, context - 1 do
            values[#values + 1] = relative_bucket(key - query, bidirectional, num_buckets, max_distance) + 1
        end
    end
    return values
end

local function normalize_mask(mask, batch, time, device, mask_dtype, name)
    local state = assert(tensor.state(mask), name .. " must be a tensor")
    assert(state.buffer.device == device, name .. " must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64" or state.buffer.dtype == "bool",
        name .. " must be float32, float64, or bool")
    local shape = state.shape
    assert(#shape == 2 and shape[1] == batch and shape[2] == time,
        name .. " must have shape [batch, time]")
    local value = state.buffer.dtype == mask_dtype and mask or mask:cast(mask_dtype)
    return value
end

local function relative_bias(stack, query_start, query_length, key_length, format)
    local table = stack.relative_buckets:slice(1, query_start + 1, query_start + query_length)
        :slice(2, 1, key_length):contiguous()
    local bias = stack.relative_attention_bias(table)
    bias = bias:permute({ 3, 1, 2 }):unsqueeze(1)
    local target = format == "bfloat16" and "float32" or format
    if bias:dtype() ~= target then bias = bias:cast(target) end
    return bias
end

local function safe_attention(scores, allowed)
    local zero = op("mul", scores, 0)
    local negative = op("sub", zero, math.huge)
    local selected = op("where", allowed, scores, negative)
    local rows = op("lt", 0, op("sum", allowed, 4, true))
    local weights = op("where", rows, softmax(op("where", rows, selected, zero), 4), zero)
    return weights
end

local function attention_forward(self, hidden, options)
    options = options or {}
    local state = tensor.state(hidden)
    assert(state and #state.shape == 3, "T5 attention expects [batch, time, width]")
    local batch, time = state.shape[1], state.shape[2]
    local format = state.buffer.dtype
    local mask_dtype = format == "bfloat16" and "float32" or format
    local inner = self.heads * self.depth
    local q = self.q(hidden):reshape({ batch, time, self.heads, self.depth }):transpose(2, 3)
    local source = options.key_value_states or hidden
    local source_state = tensor.state(source)
    local source_time = source_state.shape[2]
    local key = self.k(source):reshape({ batch, source_time, self.heads, self.depth }):transpose(2, 3)
    local value = self.v(source):reshape({ batch, source_time, self.heads, self.depth }):transpose(2, 3)
    local query_start, key_length = 0, source_time
    local cache = options.cache
    if cache ~= nil then
        if options.key_value_states ~= nil then
            if cache.cross_key == nil then
                cache.cross_key, cache.cross_value = key, value
            else
                key, value = cache.cross_key, cache.cross_value
            end
            key_length = source_state.shape[2]
        else
            query_start = cache.length or 0
            if cache.self_key ~= nil then
                key = sm.concat({ cache.self_key, key }, 3)
                value = sm.concat({ cache.self_value, value }, 3)
            end
            key_length = query_start + time
            cache.self_key, cache.self_value = key, value
            cache.length = key_length
        end
    end
    local scores = q:matmul(key:transpose(3, 4))
    local bias = options.bias
    if bias ~= nil then scores = scores + bias end
    local allowed = options.allowed
    if options.causal then
        local causal = causal_mask(hidden, time, key_length, query_start)
        if causal:dtype() ~= format then causal = causal:cast(format) end
        causal = causal:reshape({ 1, 1, time, key_length })
        allowed = allowed and op("mul", allowed, causal) or causal
    end
    local weights
    if allowed ~= nil then
        weights = safe_attention(scores, allowed)
    else
        weights = softmax(scores, 4)
    end
    if self._dropout_probability > 0 then weights = self.prob_dropout(weights) end
    local output = weights:matmul(value)
    output = output:transpose(2, 3):contiguous():reshape({ batch, time, inner })
    return self.o(output)
end

local function feed_forward_forward(self, hidden)
    if self.gated then
        local value = self.activate(self.wi_0(hidden)) * self.wi_1(hidden)
        return self.wo(self.dropout(value))
    end
    return self.wo(self.dropout(self.activate(self.wi(hidden))))
end

local function encoder_block_forward(self, hidden, context)
    local normed = self.self_norm(hidden)
    local attended = self.self_attention(normed, {
        bias = context.bias, allowed = context.allowed, causal = false,
    })
    hidden = hidden + self.attention_dropout(attended)
    local feed = self.feed_forward(self.feed_norm(hidden))
    return hidden + self.feed_dropout(feed)
end

local function decoder_block_forward(self, hidden, encoder_hidden, context, cache)
    local self_normed = self.self_norm(hidden)
    local attended = self.self_attention(self_normed, {
        bias = context.self_bias, allowed = context.self_allowed, causal = true,
        cache = cache and cache.self or nil,
    })
    hidden = hidden + self.attention_dropout(attended)
    if encoder_hidden ~= nil then
        local cross_normed = self.cross_norm(hidden)
        local crossed = self.cross_attention(cross_normed, {
            key_value_states = encoder_hidden, allowed = context.cross_allowed,
            causal = false, cache = cache and cache.cross or nil,
        })
        hidden = hidden + self.cross_dropout(crossed)
    end
    local feed = self.feed_forward(self.feed_norm(hidden))
    return hidden + self.feed_dropout(feed)
end

local function encoder_forward(self, hidden, context)
    local state = tensor.state(hidden)
    local batch, time, format = state.shape[1], state.shape[2], state.buffer.dtype
    local target = format == "bfloat16" and "float32" or format
    local allowed
    if context.mask ~= nil then
        local mask = context.mask
        if mask:dtype() ~= target then mask = mask:cast(target) end
        allowed = mask:eq(0):cast(format):unsqueeze(2):unsqueeze(2)
        allowed = allowed:expand({ batch, 1, time, time })
    end
    local bias = relative_bias(self, 0, time, time, format)
    hidden = self.dropout(hidden)
    local payload = { allowed = allowed, bias = bias, mask_dtype = target }
    for index = 1, #self.layers do
        hidden = self.layers[index](hidden, payload)
    end
    return self.final_norm(self.dropout(hidden))
end

local function decoder_forward(self, hidden, encoder_hidden, context, caches)
    local state = tensor.state(hidden)
    local batch, time, format = state.shape[1], state.shape[2], state.buffer.dtype
    local target = format == "bfloat16" and "float32" or format
    local offset = 0
    if caches ~= nil and caches[1] ~= nil then offset = caches[1].self and caches[1].self.length or 0 end
    local key_length = offset + time
    local allowed = nil
    if context.mask ~= nil then
        local mask = context.mask
        if #tensor.state(mask).shape == 2 and tensor.state(mask).shape[2] == time and offset > 0 then
            mask = mask:pad({ { 0, 0 }, { offset, 0 } }, { value = 0 })
        end
        if mask:dtype() ~= target then mask = mask:cast(target) end
        allowed = mask:eq(0):cast(format):reshape({ batch, 1, 1, key_length })
    end
    local self_bias = relative_bias(self, offset, time, key_length, format)
    local cross_allowed
    if encoder_hidden ~= nil and context.encoder_mask ~= nil then
        local mask = context.encoder_mask
        if mask:dtype() ~= target then mask = mask:cast(target) end
        cross_allowed = mask:eq(0):cast(format):reshape({ batch, 1, 1, tensor.state(encoder_hidden).shape[2] })
    end
    local payload = { self_bias = self_bias, self_allowed = allowed, cross_allowed = cross_allowed }
    hidden = self.dropout(hidden)
    for index = 1, #self.layers do
        hidden = self.layers[index](hidden, encoder_hidden, payload, caches and caches[index] or nil)
    end
    return self.final_norm(self.dropout(hidden))
end

local function model_forward(self, input_ids, options)
    local config = self._config
    local input_state = assert(tensor.state(input_ids), "T5 input_ids must be a tensor")
    assert(input_state.buffer.dtype == "int32" or input_state.buffer.dtype == "int64",
        "T5 input_ids must be int32 or int64")
    assert(#input_state.shape == 2 and input_state.shape[1] > 0 and input_state.shape[2] > 0,
        "T5 expects [batch, source_time] token IDs")
    local batch, source_time = input_state.shape[1], input_state.shape[2]
    assert(source_time <= config.context, "T5 source sequence exceeds the model context")
    local device = input_state.buffer.device
    assert(device == self.shared.weight:device(), "T5 input_ids must be on the model device")
    if tensor.state(options) then
        options = { decoder_input_ids = options }
    end
    if options == nil then options = {} end
    assert(type(options) == "table", "T5 forward options must be a table")
    for key in pairs(options) do
        assert(key == "decoder_input_ids" or key == "attention_mask" or key == "decoder_attention_mask"
            or key == "decoder_caches", "unknown T5 forward option: " .. tostring(key))
    end
    local decoder_ids = options.decoder_input_ids
    assert(decoder_ids ~= nil, "T5 forward requires decoder_input_ids")
    local decoder_state = assert(tensor.state(decoder_ids), "T5 decoder_input_ids must be a tensor")
    assert(decoder_state.buffer.dtype == "int32" or decoder_state.buffer.dtype == "int64",
        "T5 decoder_input_ids must be int32 or int64")
    assert(decoder_state.buffer.device == device and #decoder_state.shape == 2
        and decoder_state.shape[1] == batch and decoder_state.shape[2] > 0,
        "T5 decoder_input_ids must have shape [batch, time] on the input device")
    local decoder_time = decoder_state.shape[2]
    local caches = options.decoder_caches
    if caches ~= nil then
        assert(not capture.current(), "T5 decoder caches are unavailable during capture or export")
        assert(type(caches) == "table" and #caches == config.num_decoder_layers,
            "T5 decoder_caches must provide one cache per decoder layer")
        for _, cache in ipairs(caches) do
            assert(type(cache) == "table" and type(cache.self) == "table" and type(cache.cross) == "table",
                "T5 decoder cache entries must contain self and cross cache tables")
        end
    end
    local offset = caches ~= nil and caches[1].self.length or 0
    assert(offset + decoder_time <= config.context, "T5 decoder sequence exceeds the model context")
    local target = config.dtype == "bfloat16" and "float32" or config.dtype
    local encoder_mask, decoder_mask
    if options.attention_mask ~= nil then
        encoder_mask = normalize_mask(options.attention_mask, batch, source_time, device, target,
            "T5 attention_mask")
    end
    if options.decoder_attention_mask ~= nil then
        local mask = options.decoder_attention_mask
        local mask_state = assert(tensor.state(mask), "T5 decoder_attention_mask must be a tensor")
        local expected = mask_state.shape[2]
        assert(mask_state.buffer.device == device and #mask_state.shape == 2 and mask_state.shape[1] == batch
            and (expected == decoder_time or expected == offset + decoder_time),
            "T5 decoder_attention_mask must have shape [batch, time] or [batch, past + time]")
        decoder_mask = normalize_mask(mask, batch, expected, device, target, "T5 decoder_attention_mask")
    end
    local encoder_hidden = self.encoder(self.shared(input_ids), {
        mask = encoder_mask,
    })
    local decoder_hidden = self.shared(decoder_ids)
    local decoder_context = {
        mask = decoder_mask,
        encoder_mask = encoder_mask,
    }
    decoder_hidden = self.decoder(decoder_hidden, encoder_hidden, decoder_context, caches)
    return self.lm_head(decoder_hidden)
end

local function copy_parameter(target, source, label, check_tied)
    assert(source ~= nil, "missing HF T5 tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "T5 checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "T5 checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "T5 checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        if check_tied then
            assert(target:eq(value):all():get(), "HF T5 tied head does not match its embeddings")
        else
            target:copy_(value)
        end
    end)
end

local fields = { model_type = true, vocab_size = true, d_model = true, d_kv = true, d_ff = true,
    num_layers = true, num_decoder_layers = true, num_heads = true, relative_attention_num_buckets = true,
    relative_attention_max_distance = true, dropout_rate = true, layer_norm_epsilon = true,
    initializer_factor = true, feed_forward_proj = true, gated = true, dense_act_fn = true,
    tie_word_embeddings = true, context = true, max_position_embeddings = true, pad_token_id = true,
    eos_token_id = true, decoder_start_token_id = true, dtype = true, seed = true, architectures = true }

local function make_attention(device, format, width, inner, heads, depth, seed, dropout, name)
    local attention = Module(attention_forward)
    attention.heads, attention.depth = heads, depth
    attention._dropout_probability = dropout
    if dropout > 0 then
        attention:register_module("prob_dropout", nn.Dropout(dropout, { seed = seed + 17 }))
    end
    for _, projection in ipairs({ "q", "k", "v", "o" }) do
        local input_width = projection == "o" and inner or width
        local output_width = projection == "o" and width or inner
        attention:register_module(projection, nn.Linear(input_width, output_width, {
            seed = seed + #projection + 1, device = device, bias = false, dtype = format,
        }))
    end
    return attention
end

local function make_ff(device, format, width, ffn, gated, activation_name, seed, dropout)
    local ff = Module(feed_forward_forward)
    ff.gated = gated
    ff.activate = activation_for(activation_name)
    if gated then
        ff:register_module("wi_0", nn.Linear(width, ffn, { seed = seed + 1, device = device, bias = false, dtype = format }))
        ff:register_module("wi_1", nn.Linear(width, ffn, { seed = seed + 2, device = device, bias = false, dtype = format }))
    else
        ff:register_module("wi", nn.Linear(width, ffn, { seed = seed + 1, device = device, bias = false, dtype = format }))
    end
    ff:register_module("wo", nn.Linear(ffn, width, { seed = seed + 3, device = device, bias = false, dtype = format }))
    ff:register_module("dropout", nn.Dropout(dropout, { seed = seed + 4 }))
    return ff
end

function t5.new(config, device)
    assert(type(config) == "table", "T5 config must be a table")
    binding.options(config, fields, "T5")
    local vocab_size = positive_integer(config.vocab_size, "T5 vocab_size")
    local width = positive_integer(config.d_model, "T5 d_model")
    local depth = positive_integer(config.d_kv, "T5 d_kv")
    local ffn = positive_integer(config.d_ff, "T5 d_ff")
    local enc_layers = positive_integer(config.num_layers, "T5 num_layers")
    local dec_layers = config.num_decoder_layers == nil and enc_layers
        or positive_integer(config.num_decoder_layers, "T5 num_decoder_layers")
    local heads = positive_integer(config.num_heads, "T5 num_heads")
    local buckets = config.relative_attention_num_buckets == nil and 32
        or positive_integer(config.relative_attention_num_buckets, "T5 relative_attention_num_buckets")
    assert(buckets >= 2, "T5 relative_attention_num_buckets must be at least 2")
    local max_distance = config.relative_attention_max_distance == nil and 128
        or positive_integer(config.relative_attention_max_distance, "T5 relative_attention_max_distance")
    assert(max_distance > math.max(1, math.floor(buckets / 2)),
        "T5 relative_attention_max_distance must exceed half the bucket count")
    local context = config.context == nil and 512 or positive_integer(config.context, "T5 context")
    local epsilon = config.layer_norm_epsilon == nil and 1e-6 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "T5 layer_norm_epsilon must be positive and finite")
    local dropout = dropout_value(config.dropout_rate, "T5 dropout_rate", 0.1)
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "T5 dtype must be float32, float64, or bfloat16")
    local gated = config.gated == true
    local activation_name = config.dense_act_fn or "relu"
    local feed_forward_proj = config.feed_forward_proj or (gated and "gated-gelu" or "relu")
    local tie = config.tie_word_embeddings
    if tie == nil then tie = true end
    assert(type(tie) == "boolean", "T5 tie_word_embeddings must be a boolean")
    local seed = config.seed == nil and 1 or positive_integer(config.seed, "T5 seed")
    local pad_id = config.pad_token_id
    local padding_index = pad_id == 0 and 0 or nil
    local inner = heads * depth

    local model = Module(model_forward)
    local shared = nn.Embedding(vocab_size, width, {
        seed = seed + 1, device = device, dtype = format, padding_index = padding_index,
    })
    model:register_module("shared", shared)

    local encoder = Module(encoder_forward)
    encoder:register_module("relative_attention_bias", nn.Embedding(buckets, heads, {
        seed = seed + 2, device = device, dtype = format,
    }))
    encoder:register_module("final_norm", nn.RMSNorm(width, {
        epsilon = epsilon, device = device, dtype = format,
    }))
    encoder:register_module("dropout", nn.Dropout(dropout, { seed = seed + 3 }))
    local enc_list = nn.ModuleList()
    for index = 1, enc_layers do
        local layer = Module(encoder_block_forward)
        layer:register_module("self_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("self_attention", make_attention(device, format, width, inner, heads, depth,
            seed + index * 30 + 10, dropout))
        layer:register_module("attention_dropout", nn.Dropout(dropout, { seed = seed + index * 30 + 11 }))
        layer:register_module("feed_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("feed_forward", make_ff(device, format, width, ffn, gated, activation_name,
            seed + index * 30 + 12, dropout))
        layer:register_module("feed_dropout", nn.Dropout(dropout, { seed = seed + index * 30 + 13 }))
        enc_list:register_module(tostring(index), layer)
        rawset(enc_list, index, layer)
    end
    encoder:register_module("layers", enc_list)
    encoder:register_buffer("relative_buckets",
        sm.indices(build_bucket_table(context, buckets, max_distance, true), { context, context },
            { device = device, dtype = "int32" }), { persistent = false })
    model:register_module("encoder", encoder)

    local decoder = Module(decoder_forward)
    decoder:register_module("relative_attention_bias", nn.Embedding(buckets, heads, {
        seed = seed + 4, device = device, dtype = format,
    }))
    decoder:register_module("final_norm", nn.RMSNorm(width, {
        epsilon = epsilon, device = device, dtype = format,
    }))
    decoder:register_module("dropout", nn.Dropout(dropout, { seed = seed + 5 }))
    local dec_list = nn.ModuleList()
    for index = 1, dec_layers do
        local layer = Module(decoder_block_forward)
        layer:register_module("self_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("self_attention", make_attention(device, format, width, inner, heads, depth,
            seed + 100 + index * 30 + 10, dropout))
        layer:register_module("attention_dropout", nn.Dropout(dropout, { seed = seed + 100 + index * 30 + 11 }))
        layer:register_module("cross_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("cross_attention", make_attention(device, format, width, inner, heads, depth,
            seed + 100 + index * 30 + 14, dropout))
        layer:register_module("cross_dropout", nn.Dropout(dropout, { seed = seed + 100 + index * 30 + 15 }))
        layer:register_module("feed_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("feed_forward", make_ff(device, format, width, ffn, gated, activation_name,
            seed + 100 + index * 30 + 12, dropout))
        layer:register_module("feed_dropout", nn.Dropout(dropout, { seed = seed + 100 + index * 30 + 13 }))
        dec_list:register_module(tostring(index), layer)
        rawset(dec_list, index, layer)
    end
    decoder:register_module("layers", dec_list)
    decoder:register_buffer("relative_buckets",
        sm.indices(build_bucket_table(context, buckets, max_distance, false), { context, context },
            { device = device, dtype = "int32" }), { persistent = false })
    model:register_module("decoder", decoder)

    local head = nn.Linear(width, vocab_size, {
        seed = seed + 70, device = device, bias = false, dtype = format,
        weight = tie and shared.weight or nil,
    })
    model:register_module("lm_head", head)
    local normalized = t5.config_from_hf({
        model_type = "t5", vocab_size = vocab_size, d_model = width, d_kv = depth, d_ff = ffn,
        num_layers = enc_layers, num_decoder_layers = dec_layers, num_heads = heads,
        relative_attention_num_buckets = buckets, relative_attention_max_distance = max_distance,
        dropout_rate = dropout, layer_norm_epsilon = epsilon, feed_forward_proj = feed_forward_proj,
        gated = gated, dense_act_fn = activation_name, tie_word_embeddings = tie,
        max_position_embeddings = config.max_position_embeddings, context = context,
        pad_token_id = pad_id, eos_token_id = config.eos_token_id,
        decoder_start_token_id = config.decoder_start_token_id, dtype = format, seed = seed,
        architectures = config.architectures,
    })
    rawset(model, "config", normalized)
    rawset(model, "_config", normalized)
    rawset(model, "_enc_layers", enc_list)
    rawset(model, "_dec_layers", dec_list)
    rawset(model, "context", context)
    return model
end

function t5.new_caches(config)
    local caches = {}
    for index = 1, config.num_decoder_layers do
        caches[index] = { self = { length = 0 }, cross = {} }
    end
    return caches
end

function t5.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a T5 model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("shared.weight", model.shared.weight)
    put("lm_head.weight", model.lm_head.weight)
    put("encoder.final_layer_norm.weight", model.encoder.final_norm.weight)
    put("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        model.encoder.relative_attention_bias.weight)
    for index = 1, config.num_layers do
        local layer = model._enc_layers[index]
        local block = "encoder.block." .. (index - 1) .. ".layer."
        for _, name in ipairs({ "q", "k", "v", "o" }) do
            put(block .. "0.SelfAttention." .. name .. ".weight", layer.self_attention[name].weight)
        end
        put(block .. "0.layer_norm.weight", layer.self_norm.weight)
        local ff = layer.feed_forward
        if ff.gated then
            put(block .. "1.DenseReluDense.wi_0.weight", ff.wi_0.weight)
            put(block .. "1.DenseReluDense.wi_1.weight", ff.wi_1.weight)
        else
            put(block .. "1.DenseReluDense.wi.weight", ff.wi.weight)
        end
        put(block .. "1.DenseReluDense.wo.weight", ff.wo.weight)
        put(block .. "1.layer_norm.weight", layer.feed_norm.weight)
    end
    put("decoder.final_layer_norm.weight", model.decoder.final_norm.weight)
    put("decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        model.decoder.relative_attention_bias.weight)
    for index = 1, config.num_decoder_layers do
        local layer = model._dec_layers[index]
        local block = "decoder.block." .. (index - 1) .. ".layer."
        for _, name in ipairs({ "q", "k", "v", "o" }) do
            put(block .. "0.SelfAttention." .. name .. ".weight", layer.self_attention[name].weight)
            put(block .. "1.EncDecAttention." .. name .. ".weight", layer.cross_attention[name].weight)
        end
        put(block .. "0.layer_norm.weight", layer.self_norm.weight)
        put(block .. "1.layer_norm.weight", layer.cross_norm.weight)
        local ff = layer.feed_forward
        if ff.gated then
            put(block .. "2.DenseReluDense.wi_0.weight", ff.wi_0.weight)
            put(block .. "2.DenseReluDense.wi_1.weight", ff.wi_1.weight)
        else
            put(block .. "2.DenseReluDense.wi.weight", ff.wi.weight)
        end
        put(block .. "2.DenseReluDense.wo.weight", ff.wo.weight)
        put(block .. "2.layer_norm.weight", layer.feed_norm.weight)
    end
    return tensors
end

function t5.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a T5 model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "T5 weights must be a tensor table or Safetensors path")
    local expected = t5.hf_tensors(model)
    local used = {}
    local function take(key, optional)
        if tensors[key] == nil then
            assert(optional, "missing HF T5 tensor: " .. key)
            return nil
        end
        used[key] = true
        return tensors[key]
    end
    copy_parameter(model.shared.weight, take("shared.weight"), "shared.weight")
    local tied = config.tie_word_embeddings
    local head = take("lm_head.weight", tied)
    if head ~= nil then
        copy_parameter(model.lm_head.weight, head, "lm_head.weight", tied)
    elseif not tied then
        error("missing HF T5 tensor: lm_head.weight", 0)
    else
        sm.no_grad(function() model.lm_head.weight:copy_(model.shared.weight) end)
    end
    copy_parameter(model.encoder.final_norm.weight,
        take("encoder.final_layer_norm.weight"), "encoder.final_layer_norm.weight")
    copy_parameter(model.encoder.relative_attention_bias.weight,
        take("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for index = 1, config.num_layers do
        local layer = model._enc_layers[index]
        local block = "encoder.block." .. (index - 1) .. ".layer."
        for _, name in ipairs({ "q", "k", "v", "o" }) do
            local key = block .. "0.SelfAttention." .. name .. ".weight"
            copy_parameter(layer.self_attention[name].weight, take(key), key)
        end
        local norm = block .. "0.layer_norm.weight"
        copy_parameter(layer.self_norm.weight, take(norm), norm)
        local ff = layer.feed_forward
        if ff.gated then
            for _, name in ipairs({ "wi_0", "wi_1" }) do
                local key = block .. "1.DenseReluDense." .. name .. ".weight"
                copy_parameter(ff[name].weight, take(key), key)
            end
        else
            local key = block .. "1.DenseReluDense.wi.weight"
            copy_parameter(ff.wi.weight, take(key), key)
        end
        local wo = block .. "1.DenseReluDense.wo.weight"
        copy_parameter(ff.wo.weight, take(wo), wo)
        local feed_norm = block .. "1.layer_norm.weight"
        copy_parameter(layer.feed_norm.weight, take(feed_norm), feed_norm)
    end
    copy_parameter(model.decoder.final_norm.weight,
        take("decoder.final_layer_norm.weight"), "decoder.final_layer_norm.weight")
    copy_parameter(model.decoder.relative_attention_bias.weight,
        take("decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
        "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    for index = 1, config.num_decoder_layers do
        local layer = model._dec_layers[index]
        local block = "decoder.block." .. (index - 1) .. ".layer."
        for _, name in ipairs({ "q", "k", "v", "o" }) do
            local self_key = block .. "0.SelfAttention." .. name .. ".weight"
            copy_parameter(layer.self_attention[name].weight, take(self_key), self_key)
            local cross_key = block .. "1.EncDecAttention." .. name .. ".weight"
            copy_parameter(layer.cross_attention[name].weight, take(cross_key), cross_key)
        end
        local self_norm = block .. "0.layer_norm.weight"
        copy_parameter(layer.self_norm.weight, take(self_norm), self_norm)
        local cross_norm = block .. "1.layer_norm.weight"
        copy_parameter(layer.cross_norm.weight, take(cross_norm), cross_norm)
        local ff = layer.feed_forward
        if ff.gated then
            for _, name in ipairs({ "wi_0", "wi_1" }) do
                local key = block .. "2.DenseReluDense." .. name .. ".weight"
                copy_parameter(ff[name].weight, take(key), key)
            end
        else
            local key = block .. "2.DenseReluDense.wi.weight"
            copy_parameter(ff.wi.weight, take(key), key)
        end
        local wo = block .. "2.DenseReluDense.wo.weight"
        copy_parameter(ff.wo.weight, take(wo), wo)
        local feed_norm = block .. "2.layer_norm.weight"
        copy_parameter(layer.feed_norm.weight, take(feed_norm), feed_norm)
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF T5 tensor: " .. tostring(key))
    end
    return model
end

function t5.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "T5 directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "T5 save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown T5 save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a T5 model")
    local tensors = t5.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "T5 save_pretrained weights must be a nonempty path")
    local weight_path = files.destination(directory .. "/" .. weights)
    local config_path = files.destination(directory .. "/config.json")
    assert(weight_path ~= config_path, "T5 weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "T5 output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local data = {
        model_type = "t5", vocab_size = config.vocab_size, d_model = config.d_model, d_kv = config.d_kv,
        d_ff = config.d_ff, num_layers = config.num_layers, num_decoder_layers = config.num_decoder_layers,
        num_heads = config.num_heads, relative_attention_num_buckets = config.relative_attention_num_buckets,
        relative_attention_max_distance = config.relative_attention_max_distance,
        dropout_rate = config.dropout_rate, layer_norm_epsilon = config.layer_norm_epsilon,
        initializer_factor = config.initializer_factor, feed_forward_proj = config.feed_forward_proj,
        tie_word_embeddings = config.tie_word_embeddings, context = config.context,
        max_position_embeddings = config.max_position_embeddings, pad_token_id = config.pad_token_id,
        eos_token_id = config.eos_token_id, decoder_start_token_id = config.decoder_start_token_id,
        torch_dtype = config.dtype, architectures = config.architectures,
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
    assert(type(options) == "table", "T5 from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown T5 from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = t5.config_from_hf(raw_config)
    if options.context ~= nil then
        assert(positive_integer(options.context, "T5 context") <= config.context,
            "T5 context override cannot exceed the saved model context")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "T5 dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "T5 weights not found in " .. directory)
    end
    local model = t5.new(config, options.device)
    return t5.load_hf_weights(model, directory .. "/" .. weights)
end

function t5.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "T5 directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return t5
