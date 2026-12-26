-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Dropout = require("snowmoon.nn.dropout")
local LayerNorm = require("snowmoon.nn.layer_norm")
local Linear = require("snowmoon.nn.linear").new
local Module = require("snowmoon.nn.module")
local activation = require("snowmoon.nn.activation")
local binding = require("snowmoon.nn.parameter_binding")
local init = require("snowmoon.nn.init")
local container = require("snowmoon.nn.container")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local op = require("snowmoon.ops.registry").call
local random = require("snowmoon.core.random")
local softmax = require("snowmoon.ops.composites.softmax").softmax
local tensor = require("snowmoon.core.tensor")

local transformer = {}

local layer_fields = { seed = true, device = true, bias = true, dim_feedforward = true,
    dropout = true, activation = true, norm_first = true, layer_norm_eps = true, causal = true,
    dtype = true }
local activation_names = { relu = true, gelu = true, silu = true }
local encoder_option_names = { mask = true, src_mask = true, padding_mask = true, src_key_padding_mask = true }
local decoder_option_names = {
    mask = true, self_mask = true, tgt_mask = true,
    memory_mask = true, cross_mask = true,
    padding_mask = true, self_padding_mask = true, tgt_key_padding_mask = true,
    memory_padding_mask = true, memory_key_padding_mask = true, cross_padding_mask = true,
}

local function positive_integer(value, message)
    assert(type(value) == "number" and value >= 1 and value % 1 == 0 and value < 2^53, message)
    return value
end

local function seed_stream(seed)
    local draw = seed == nil and math.random or random(seed)
    return function()
        local value = math.floor(draw() * 2147483646) + 1
        if value < 1 then return 1 end
        if value > 2147483646 then return 2147483646 end
        return value
    end
end

local function alias_option(options, names, label)
    local value
    for _, name in ipairs(names) do
        if options[name] ~= nil then
            assert(value == nil, label .. " was specified more than once")
            value = options[name]
        end
    end
    return value
end

local function parse_encoder_arguments(mask, padding_mask)
    if mask ~= nil and type(mask) == "table" and getmetatable(mask) == nil then
        assert(padding_mask == nil, "TransformerEncoder forward options cannot combine a table with positional masks")
        for key in pairs(mask) do
            assert(encoder_option_names[key], "unknown TransformerEncoder forward option: " .. tostring(key))
        end
        local value = alias_option(mask, { "mask", "src_mask" }, "encoder mask")
        local padding = alias_option(mask, { "padding_mask", "src_key_padding_mask" }, "encoder padding_mask")
        return value, padding
    end
    return mask, padding_mask
end

local function parse_decoder_arguments(self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    if self_mask ~= nil and type(self_mask) == "table" and getmetatable(self_mask) == nil then
        assert(memory_mask == nil and self_padding_mask == nil and memory_padding_mask == nil,
            "TransformerDecoder forward options cannot combine a table with positional masks")
        for key in pairs(self_mask) do
            assert(decoder_option_names[key], "unknown TransformerDecoder forward option: " .. tostring(key))
        end
        local value = alias_option(self_mask, { "self_mask", "mask", "tgt_mask" }, "decoder self mask")
        local memory = alias_option(self_mask, { "memory_mask", "cross_mask" }, "decoder memory mask")
        local padding = alias_option(self_mask, { "self_padding_mask", "padding_mask", "tgt_key_padding_mask" },
            "decoder self padding_mask")
        local memory_padding = alias_option(self_mask,
            { "memory_padding_mask", "memory_key_padding_mask", "cross_padding_mask" }, "decoder memory padding_mask")
        return value, memory, padding, memory_padding
    end
    return self_mask, memory_mask, self_padding_mask, memory_padding_mask
end

local function normalize_mask(mask, batch, heads, queries, keys, device, name, format)
    local state = tensor.state(mask)
    local expected_format = format == "float64" and "float64" or "float32"
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bool"),
        name .. " must be a float32 or bool tensor or float64 tensor")
    assert(state.buffer.device == device, name .. " must be on the input device")
    local value = state.buffer.dtype == "bool" and mask:cast(expected_format) or mask
    value = value:contiguous()
    local shape = state.shape
    if #shape == 2 then
        assert(shape[1] == queries and shape[2] == keys,
            ("%s shape must be {time, time} or broadcastable to {batch, heads, time, time}"):format(name))
        return value:reshape({ 1, 1, queries, keys })
    elseif #shape == 3 then
        assert(shape[1] == batch and shape[2] == queries and shape[3] == keys,
            ("%s shape must be {batch, time, time}"):format(name))
        return value:reshape({ batch, 1, queries, keys })
    elseif #shape == 4 then
        assert((shape[1] == 1 or shape[1] == batch) and (shape[2] == 1 or shape[2] == heads)
            and (shape[3] == 1 or shape[3] == queries) and (shape[4] == 1 or shape[4] == keys),
            ("%s shape must broadcast to {batch, heads, queries, keys}"):format(name))
        return value
    end
    error(name .. " must be a 2D, 3D, or 4D tensor", 2)
end

local function normalize_padding_mask(mask, batch, keys, device, name, format)
    local state = tensor.state(mask)
    local expected_format = format == "float64" and "float64" or "float32"
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bool"),
        name .. " must be a float32 or bool tensor or float64 tensor")
    assert(state.buffer.device == device, name .. " must be on the input device")
    assert(#state.shape == 2 and state.shape[1] == batch and state.shape[2] == keys,
        name .. " must have shape {batch, time} with zero for valid positions")
    local value = state.buffer.dtype == "bool" and mask:cast(expected_format) or mask
    local valid = value:contiguous():eq(0)
    return (1 - valid):reshape({ batch, 1, 1, keys })
end

local function attention_block(mask, padding_mask, batch, heads, queries, keys, device, label, format)
    local block
    if mask ~= nil then
        block = normalize_mask(mask, batch, heads, queries, keys, device, label .. " mask", format)
    end
    if padding_mask ~= nil then
        local padding = normalize_padding_mask(padding_mask, batch, keys, device,
            label .. " padding_mask", format)
        block = block and block + padding or padding
    end
    return block
end

local function validate_sequence(value, width, label)
    local state = tensor.state(value)
    assert(state and #state.shape == 3 and state.shape[1] > 0 and state.shape[2] > 0
        and state.shape[3] == width,
        ("%s expects [batch, time, %d] with positive batch and time"):format(label, width))
    return state.shape[1], state.shape[2], state.buffer.device
end

local function split_heads(self, projected, batch, time)
    return projected:reshape({ batch, time, self._heads, self._depth }):transpose(2, 3)
end

local function merge_heads(value, batch, time, width)
    return value:transpose(2, 3):contiguous():reshape({ batch, time, width })
end

local function multihead_attention_forward(self, query_input, key_value_input, options)
    assert(type(options) == "table", "Transformer attention expects an options table")
    for key in pairs(options) do
        assert(key == "causal" or key == "block", "unknown Transformer attention option: " .. tostring(key))
    end
    local batch, queries, device = validate_sequence(query_input, self._width, self._name .. " query")
    local key_batch, keys = validate_sequence(key_value_input, self._width, self._name .. " key/value")
    assert(batch == key_batch, "Transformer attention query and key/value batch sizes must match")
    local causal = options.causal
    assert(causal == nil or type(causal) == "boolean", "Transformer attention causal must be a boolean")
    if causal then
        assert(queries == keys, "Transformer causal self-attention requires equal query and key lengths")
    end
    local block = options.block
    if block ~= nil then
        local state = tensor.state(block)
        assert(state and state.buffer.device == device
            and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64") and #state.shape == 4,
            "Transformer attention block mask must be a broadcastable FP32 or FP64 4D tensor")
        assert((state.shape[1] == 1 or state.shape[1] == batch)
            and (state.shape[2] == 1 or state.shape[2] == self._heads)
            and (state.shape[3] == 1 or state.shape[3] == queries)
            and (state.shape[4] == 1 or state.shape[4] == keys),
            "Transformer attention block mask must broadcast to query/key dimensions")
    end

    local query = split_heads(self, self.q_proj(query_input), batch, queries)
    local key = split_heads(self, self.k_proj(key_value_input), batch, keys)
    local value = split_heads(self, self.v_proj(key_value_input), batch, keys)
    local scores = query:matmul(key:transpose(3, 4)) / math.sqrt(self._depth)

    local allowed
    if block ~= nil then allowed = block:eq(0) end
    if causal then
        local mask = causal_mask(query_input, queries, keys, 0)
        if allowed then
            allowed = allowed * mask
        else
            allowed = mask:reshape({ 1, 1, queries, keys })
        end
    end

    local weights, rows
    if allowed then
        rows = op("lt", 0, allowed:sum(4, true))
        local selected = op("where", allowed, scores, -math.huge)
        weights = op("where", rows, softmax(op("where", rows, selected, 0), 4), 0)
        if self._has_dropout then
            local dropped = self.dropout(weights)
            weights = op("where", rows, op("where", allowed, dropped, 0), 0)
        end
    else
        weights = softmax(scores, 4)
        if self._has_dropout then weights = self.dropout(weights) end
    end
    local output = weights:matmul(value)
    if allowed then output = op("where", rows, output, 0) end
    output = merge_heads(output, batch, queries, self._width)
    return self.out_proj(output)
end

local function make_attention(width, heads, next_seed, device, bias, dropout_probability, format)
    local attention = Module(multihead_attention_forward)
    attention._name, attention._width, attention._heads, attention._depth = "TransformerAttention",
        width, heads, width / heads
    attention._has_dropout = dropout_probability > 0
    attention:register_module("q_proj", Linear(width, width,
        { seed = next_seed(), device = device, bias = bias, dtype = format }))
    attention:register_module("k_proj", Linear(width, width,
        { seed = next_seed(), device = device, bias = bias, dtype = format }))
    attention:register_module("v_proj", Linear(width, width,
        { seed = next_seed(), device = device, bias = bias, dtype = format }))
    attention:register_module("out_proj", Linear(width, width,
        { seed = next_seed(), device = device, bias = bias, dtype = format }))
    if attention._has_dropout then
        attention:register_module("dropout", Dropout(dropout_probability, { seed = next_seed() }))
    end
    return attention
end

local function feed_forward(self, hidden)
    return self.linear2(self.dropout(self.activation(self.linear1(hidden))))
end

local function encoder_layer_forward(self, input, mask, padding_mask)
    if tensor.state(input) and input:dtype() == "bfloat16" then
        return encoder_layer_forward(self, input:cast("float32"), mask, padding_mask):cast("bfloat16")
    end
    mask, padding_mask = parse_encoder_arguments(mask, padding_mask)
    local batch, time, device = validate_sequence(input, self._width, self._name)
    local block = attention_block(mask, padding_mask, batch, self._heads, time, time, device, self._name,
        input:dtype())
    local hidden = input
    if self._norm_first then
        local normalized = self.norm1(hidden)
        local attended = self.self_attn(normalized, normalized, { causal = self._causal, block = block })
        hidden = hidden + self.dropout1(attended)
        hidden = hidden + self.dropout2(feed_forward(self, self.norm2(hidden)))
    else
        local attended = self.self_attn(hidden, hidden, { causal = self._causal, block = block })
        hidden = self.norm1(hidden + self.dropout1(attended))
        hidden = self.norm2(hidden + self.dropout2(feed_forward(self, hidden)))
    end
    return hidden
end

local function decoder_layer_forward(self, target, memory, self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    local target_state, memory_state = tensor.state(target), tensor.state(memory)
    if (target_state and target_state.buffer.dtype == "bfloat16")
        or (memory_state and memory_state.buffer.dtype == "bfloat16") then
        local wide_target = target_state.buffer.dtype == "bfloat16" and target:cast("float32") or target
        local wide_memory = memory_state.buffer.dtype == "bfloat16" and memory:cast("float32") or memory
        return decoder_layer_forward(self, wide_target, wide_memory, self_mask, memory_mask,
            self_padding_mask, memory_padding_mask):cast("bfloat16")
    end
    self_mask, memory_mask, self_padding_mask, memory_padding_mask = parse_decoder_arguments(
        self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    local batch, target_time, device = validate_sequence(target, self._width, self._name .. " target")
    local memory_batch, memory_time = validate_sequence(memory, self._width, self._name .. " memory")
    assert(batch == memory_batch, self._name .. " target and memory batch sizes must match")
    local self_block = attention_block(self_mask, self_padding_mask, batch, self._heads,
        target_time, target_time, device, self._name .. " self", target_state.buffer.dtype)
    local cross_block = attention_block(memory_mask, memory_padding_mask, batch, self._heads,
        target_time, memory_time, device, self._name .. " cross", target_state.buffer.dtype)
    local hidden = target
    if self._norm_first then
        local normalized = self.norm1(hidden)
        local attended = self.self_attn(normalized, normalized, { causal = self._causal, block = self_block })
        hidden = hidden + self.dropout1(attended)
        normalized = self.norm2(hidden)
        local cross = self.cross_attn(normalized, memory, { causal = false, block = cross_block })
        hidden = hidden + self.dropout2(cross)
        hidden = hidden + self.dropout3(feed_forward(self, self.norm3(hidden)))
    else
        local attended = self.self_attn(hidden, hidden, { causal = self._causal, block = self_block })
        hidden = self.norm1(hidden + self.dropout1(attended))
        local cross = self.cross_attn(hidden, memory, { causal = false, block = cross_block })
        hidden = self.norm2(hidden + self.dropout2(cross))
        hidden = self.norm3(hidden + self.dropout3(feed_forward(self, hidden)))
    end
    return hidden
end

local function build_layer(kind, width, head_count, options)
    local label = kind == "encoder" and "TransformerEncoderLayer" or "TransformerDecoderLayer"
    positive_integer(width, label .. " d_model must be a positive integer")
    positive_integer(head_count, label .. " nhead must be a positive integer")
    assert(width % head_count == 0, label .. " width must be divisible by nhead")
    if options == nil then options = {} end
    binding.options(options, layer_fields, label)
    assert(options.bias == nil or type(options.bias) == "boolean", label .. " bias must be a boolean")
    local use_bias = options.bias ~= false
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        label .. " dtype must be float32 or bfloat16 or float64")
    local dropout = options.dropout == nil and 0.1 or options.dropout
    assert(type(dropout) == "number" and dropout >= 0 and dropout < 1,
        label .. " dropout must be a number in [0, 1)")
    local feed_forward_width = options.dim_feedforward == nil and 4 * width or options.dim_feedforward
    positive_integer(feed_forward_width, label .. " dim_feedforward must be a positive integer")
    local activation_name = options.activation == nil and "relu" or options.activation
    assert(type(activation_name) == "string" and activation_names[activation_name],
        label .. " activation must be 'relu', 'gelu', or 'silu'")
    local norm_first = false
    if options.norm_first ~= nil then norm_first = options.norm_first end
    assert(type(norm_first) == "boolean", label .. " norm_first must be a boolean")
    local epsilon = options.layer_norm_eps == nil and 1e-5 or options.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        label .. " layer_norm_eps must be positive and finite")
    local causal = kind == "decoder"
    if options.causal ~= nil then causal = options.causal end
    assert(type(causal) == "boolean", label .. " causal must be a boolean")

    local next_seed = seed_stream(options.seed)
    local device = binding.device(options.device)
    local layer = Module(kind == "encoder" and encoder_layer_forward or decoder_layer_forward)
    layer._name, layer._width, layer._heads, layer._depth = label, width, head_count, width / head_count
    layer._causal, layer._norm_first = causal, norm_first
    layer._config = { kind = kind, width = width, heads = head_count, options = {
        seed = options.seed, device = device, bias = use_bias, dim_feedforward = feed_forward_width,
        dropout = dropout, activation = activation_name, norm_first = norm_first,
        layer_norm_eps = epsilon, causal = causal, dtype = format,
    } }
    layer.norm_first, layer.causal = norm_first, causal

    layer:register_module("self_attn", make_attention(width, head_count, next_seed, device, use_bias, dropout, format))
    if kind == "decoder" then
        layer:register_module("cross_attn", make_attention(width, head_count, next_seed, device, use_bias, dropout, format))
    end
    layer:register_module("linear1", Linear(width, feed_forward_width,
        { seed = next_seed(), device = device, bias = use_bias, dtype = format }))
    layer:register_module("dropout", Dropout(dropout, { seed = next_seed() }))
    local activation_module = activation_name == "relu" and activation.ReLU()
        or (activation_name == "gelu" and activation.GELU() or activation.SiLU())
    layer:register_module("activation", activation_module)
    layer:register_module("linear2", Linear(feed_forward_width, width,
        { seed = next_seed(), device = device, bias = use_bias, dtype = format }))
    layer:register_module("norm1", LayerNorm(width, { epsilon = epsilon, device = device, dtype = format }))
    layer:register_module("norm2", LayerNorm(width, { epsilon = epsilon, device = device, dtype = format }))
    if kind == "decoder" then
        layer:register_module("norm3", LayerNorm(width, { epsilon = epsilon, device = device, dtype = format }))
    end
    layer:register_module("dropout1", Dropout(dropout, { seed = next_seed() }))
    layer:register_module("dropout2", Dropout(dropout, { seed = next_seed() }))
    if kind == "decoder" then
        layer:register_module("dropout3", Dropout(dropout, { seed = next_seed() }))
    end
    return layer
end

function transformer.TransformerEncoderLayer(d_model, nhead, options)
    return build_layer("encoder", d_model, nhead, options)
end

function transformer.TransformerDecoderLayer(d_model, nhead, options)
    return build_layer("decoder", d_model, nhead, options)
end

local function clone_layer(layer, kind, label, index)
    local config = type(layer) == "table" and rawget(layer, "_config") or nil
    assert(config and config.kind == kind,
        label .. " expects a TransformerEncoderLayer/TransformerDecoderLayer or a factory function")
    local options = {}
    for key, value in pairs(config.options) do options[key] = value end
    local parameters = layer:parameters()
    if parameters[1] then options.device = tensor.state(parameters[1]).buffer.device end
    if index and index > 1 then
        if options.seed ~= nil then
            options.seed = ((options.seed + index * 48271) % 2147483646) + 1
        else
            options.seed = math.random(1, 2147483646)
        end
    end
    local copy = build_layer(config.kind, config.width, config.heads, options)
    copy:load_state_dict(layer:state_dict())
    local mode = rawget(layer, "_training")
    if mode ~= nil then copy:train(mode) end
    return copy
end

local function build_layers(layer, num_layers, kind, label)
    positive_integer(num_layers, label .. " num_layers must be a positive integer")
    assert(type(layer) == "function" or type(layer) == "table",
        label .. " expects a Transformer layer or a factory function")
    local layers = {}
    for index = 1, num_layers do
        local child
        if type(layer) == "function" then
            child = layer(index)
        else
            child = clone_layer(layer, kind, label, index)
        end
        assert(child and type(child.forward) == "function", label .. " factory must return a module")
        layers[index] = child
    end
    return layers
end

local function normalize_norm_options(options)
    if options == nil then return nil end
    if type(options) == "table" and rawget(options, "forward") ~= nil then return options end
    assert(type(options) == "table" and getmetatable(options) == nil, "Transformer options must be a table")
    for key in pairs(options) do
        assert(key == "norm", "unknown Transformer option: " .. tostring(key))
    end
    local norm = options.norm
    assert(norm == nil or (type(norm) == "table" and type(norm.forward) == "function"),
        "Transformer norm option must be a module")
    return norm
end

local function encoder_stack_forward(self, input, mask, padding_mask)
    if tensor.state(input) and input:dtype() == "bfloat16" then
        return encoder_stack_forward(self, input:cast("float32"), mask, padding_mask):cast("bfloat16")
    end
    mask, padding_mask = parse_encoder_arguments(mask, padding_mask)
    local hidden = input
    for index = 1, #self.layers do hidden = self.layers[index](hidden, mask, padding_mask) end
    if self._has_norm then hidden = self.norm(hidden) end
    return hidden
end

local function decoder_stack_forward(self, target, memory, self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    local target_state, memory_state = tensor.state(target), tensor.state(memory)
    if (target_state and target_state.buffer.dtype == "bfloat16")
        or (memory_state and memory_state.buffer.dtype == "bfloat16") then
        local wide_target = target_state.buffer.dtype == "bfloat16" and target:cast("float32") or target
        local wide_memory = memory_state.buffer.dtype == "bfloat16" and memory:cast("float32") or memory
        return decoder_stack_forward(self, wide_target, wide_memory, self_mask, memory_mask,
            self_padding_mask, memory_padding_mask):cast("bfloat16")
    end
    self_mask, memory_mask, self_padding_mask, memory_padding_mask = parse_decoder_arguments(
        self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    local hidden = target
    for index = 1, #self.layers do
        hidden = self.layers[index](hidden, memory, self_mask, memory_mask, self_padding_mask, memory_padding_mask)
    end
    if self._has_norm then hidden = self.norm(hidden) end
    return hidden
end

function transformer.TransformerEncoder(layer, num_layers, options)
    local norm = normalize_norm_options(options)
    local parent = Module(encoder_stack_forward)
    parent:register_module("layers", container.ModuleList(build_layers(layer, num_layers, "encoder", "TransformerEncoder")))
    parent._has_norm = norm ~= nil
    if norm ~= nil then parent:register_module("norm", norm) end
    return parent
end

function transformer.TransformerDecoder(layer, num_layers, options)
    local norm = normalize_norm_options(options)
    local parent = Module(decoder_stack_forward)
    parent:register_module("layers", container.ModuleList(build_layers(layer, num_layers, "decoder", "TransformerDecoder")))
    parent._has_norm = norm ~= nil
    if norm ~= nil then parent:register_module("norm", norm) end
    return parent
end


local wrapper_fields = { seed = true, device = true, bias = true, dim_feedforward = true,
    dropout = true, activation = true, norm_first = true, layer_norm_eps = true,
    num_encoder_layers = true, num_decoder_layers = true,
    encoder_causal = true, decoder_causal = true,
    custom_encoder = true, custom_decoder = true, dtype = true }

local wrapper_forward_fields = {
    src_mask = true, tgt_mask = true, memory_mask = true, cross_mask = true,
    src_key_padding_mask = true, src_padding_mask = true,
    tgt_key_padding_mask = true, tgt_padding_mask = true,
    memory_key_padding_mask = true, memory_padding_mask = true,
    cross_padding_mask = true,
}

local function wrapper_is_module(value)
    return type(value) == "table" and type(value.parameters) == "function"
        and rawget(value, "forward") ~= nil and type(value.forward) == "function"
end

local function parse_wrapper_arguments(src_mask, tgt_mask, memory_mask,
    src_key_padding_mask, tgt_key_padding_mask, memory_key_padding_mask)
    if src_mask ~= nil and type(src_mask) == "table" and getmetatable(src_mask) == nil then
        assert(tgt_mask == nil and memory_mask == nil and src_key_padding_mask == nil
            and tgt_key_padding_mask == nil and memory_key_padding_mask == nil,
            "Transformer forward options cannot combine a table with positional masks")
        for key in pairs(src_mask) do
            assert(wrapper_forward_fields[key], "unknown Transformer forward option: " .. tostring(key))
        end
        local options = src_mask
        local src = options.src_mask
        local tgt = options.tgt_mask
        local memory = alias_option(options, { "memory_mask", "cross_mask" }, "Transformer memory mask")
        local src_padding = alias_option(options,
            { "src_key_padding_mask", "src_padding_mask" }, "Transformer src key padding_mask")
        local tgt_padding = alias_option(options,
            { "tgt_key_padding_mask", "tgt_padding_mask" }, "Transformer tgt key padding_mask")
        local memory_padding = alias_option(options,
            { "memory_key_padding_mask", "memory_padding_mask", "cross_padding_mask" },
            "Transformer memory key padding_mask")
        return src, tgt, memory, src_padding, tgt_padding, memory_padding
    end
    return src_mask, tgt_mask, memory_mask, src_key_padding_mask, tgt_key_padding_mask,
        memory_key_padding_mask
end

local function transformer_forward(self, src, tgt, ...)
    local src_state, tgt_state = tensor.state(src), tensor.state(tgt)
    if (src_state and src_state.buffer.dtype == "bfloat16")
        or (tgt_state and tgt_state.buffer.dtype == "bfloat16") then
        local wide_src = src_state.buffer.dtype == "bfloat16" and src:cast("float32") or src
        local wide_tgt = tgt_state.buffer.dtype == "bfloat16" and tgt:cast("float32") or tgt
        return transformer_forward(self, wide_src, wide_tgt, ...):cast("bfloat16")
    end
    local count = select("#", ...)
    assert(count <= 6, "Transformer forward accepts at most 6 positional arguments")
    local src_mask = select(1, ...)
    local tgt_mask = select(2, ...)
    local memory_mask = select(3, ...)
    local src_key_padding_mask = select(4, ...)
    local tgt_key_padding_mask = select(5, ...)
    local memory_key_padding_mask = select(6, ...)
    if src_mask ~= nil and type(src_mask) == "table" and getmetatable(src_mask) == nil then
        assert(count == 1, "Transformer forward options cannot combine a table with positional masks")
    end
    src_mask, tgt_mask, memory_mask, src_key_padding_mask, tgt_key_padding_mask,
        memory_key_padding_mask = parse_wrapper_arguments(src_mask, tgt_mask, memory_mask,
            src_key_padding_mask, tgt_key_padding_mask, memory_key_padding_mask)
    local src_state = tensor.state(src)
    assert(src_state ~= nil and #src_state.shape == 3 and src_state.shape[1] > 0
        and src_state.shape[2] > 0 and src_state.shape[3] == self._width,
        ("Transformer expects src with shape [batch, time, %d]"):format(self._width))
    local tgt_state = tensor.state(tgt)
    assert(tgt_state ~= nil and #tgt_state.shape == 3 and tgt_state.shape[1] > 0
        and tgt_state.shape[2] > 0 and tgt_state.shape[3] == self._width,
        ("Transformer expects target with shape [batch, time, %d]"):format(self._width))
    assert(src_state.shape[1] == tgt_state.shape[1],
        "Transformer source and target batch sizes must match")
    local memory = self.encoder(src, src_mask, src_key_padding_mask)
    return self.decoder(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask,
        memory_key_padding_mask)
end

function transformer.Transformer(d_model, nhead, options)
    local label = "Transformer"
    positive_integer(d_model, label .. " d_model must be a positive integer")
    positive_integer(nhead, label .. " nhead must be a positive integer")
    assert(d_model % nhead == 0, label .. " width must be divisible by nhead")
    if options == nil then options = {} end
    binding.options(options, wrapper_fields, label)
    local num_encoder_layers = options.num_encoder_layers == nil and 6
        or positive_integer(options.num_encoder_layers, label .. " num_encoder_layers must be a positive integer")
    local num_decoder_layers = options.num_decoder_layers == nil and 6
        or positive_integer(options.num_decoder_layers, label .. " num_decoder_layers must be a positive integer")
    local feed_forward_width = options.dim_feedforward == nil and 4 * d_model
        or positive_integer(options.dim_feedforward, label .. " dim_feedforward must be a positive integer")
    local dropout = options.dropout == nil and 0.1 or options.dropout
    assert(type(dropout) == "number" and dropout >= 0 and dropout < 1,
        label .. " dropout must be a number in [0, 1)")
    local activation_name = options.activation == nil and "relu" or options.activation
    assert(type(activation_name) == "string" and activation_names[activation_name],
        label .. " activation must be 'relu', 'gelu', or 'silu'")
    local norm_first = false
    if options.norm_first ~= nil then norm_first = options.norm_first end
    assert(type(norm_first) == "boolean", label .. " norm_first must be a boolean")
    local epsilon = options.layer_norm_eps == nil and 1e-5 or options.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        label .. " layer_norm_eps must be positive and finite")
    local use_bias = true
    if options.bias ~= nil then use_bias = options.bias end
    assert(type(use_bias) == "boolean", label .. " bias must be a boolean")
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        label .. " dtype must be float32 or bfloat16 or float64")
    local encoder_causal = false
    if options.encoder_causal ~= nil then encoder_causal = options.encoder_causal end
    assert(type(encoder_causal) == "boolean", label .. " encoder_causal must be a boolean")
    local decoder_causal = true
    if options.decoder_causal ~= nil then decoder_causal = options.decoder_causal end
    assert(type(decoder_causal) == "boolean", label .. " decoder_causal must be a boolean")
    local custom_encoder, custom_decoder = options.custom_encoder, options.custom_decoder
    if custom_encoder ~= nil then
        assert(wrapper_is_module(custom_encoder), label .. " custom_encoder must be a Snowmoon module")
    end
    if custom_decoder ~= nil then
        assert(wrapper_is_module(custom_decoder), label .. " custom_decoder must be a Snowmoon module")
    end
    local target_device = binding.device(options.device)
    local stream = seed_stream(options.seed)

    local shared = {
        device = target_device, bias = use_bias, dim_feedforward = feed_forward_width,
        dropout = dropout, activation = activation_name, norm_first = norm_first,
        layer_norm_eps = epsilon, dtype = format,
    }
    local function make_layer(kind)
        local layer_options = {}
        for key, value in pairs(shared) do layer_options[key] = value end
        if kind == "encoder" then
            layer_options.causal = encoder_causal
        else
            layer_options.causal = decoder_causal
        end
        if options.seed ~= nil then layer_options.seed = stream() end
        return build_layer(kind, d_model, nhead, layer_options)
    end

    local encoder
    if custom_encoder ~= nil then
        encoder = custom_encoder
    else
        local norm = LayerNorm(d_model, { epsilon = epsilon, device = target_device, bias = use_bias,
            dtype = format })
        encoder = transformer.TransformerEncoder(function() return make_layer("encoder") end,
            num_encoder_layers, { norm = norm })
    end
    local decoder
    if custom_decoder ~= nil then
        decoder = custom_decoder
    else
        local norm = LayerNorm(d_model, { epsilon = epsilon, device = target_device, bias = use_bias,
            dtype = format })
        decoder = transformer.TransformerDecoder(function() return make_layer("decoder") end,
            num_decoder_layers, { norm = norm })
    end

    local model = Module(transformer_forward)
    model:register_module("encoder", encoder)
    model:register_module("decoder", decoder)
    model._name, model._width, model._nhead = label, d_model, nhead
    model.d_model, model.nhead = d_model, nhead
    model.norm_first = norm_first
    model.encoder_causal, model.decoder_causal = encoder_causal, decoder_causal

    -- Match PyTorch nn.Transformer._reset_parameters: all rank > 1 parameters,
    -- including those of custom encoder/decoder modules, receive Xavier uniform init.
    for _, parameter in ipairs(model:parameters()) do
        local state = tensor.state(parameter)
        if #state.shape > 1 then
            local init_options = nil
            if options.seed ~= nil then init_options = { seed = stream() } end
            init.xavier_uniform_(parameter, init_options)
        end
    end
    return model
end

return transformer
