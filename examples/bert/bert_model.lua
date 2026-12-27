-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal BERT encoder adapter with HuggingFace BERT config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_bert.py / configuration_bert.py.

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local binding = require("snowmoon.nn.parameter_binding")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local bert = {}

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function dropout_value(value, label, default)
    if value == nil or value == json.null then return default end
    assert(type(value) == "number" and value >= 0 and value < 1 and value == value,
        label .. " must be finite in [0, 1)")
    return value
end

local function optional_token_id(value, label)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
        label .. " must be a non-negative exact integer")
    return value
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read BERT file: " .. path)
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
    error("unsupported BERT hidden_act: " .. tostring(name), 2)
end

local function copy_parameter(target, source, label)
    assert(source ~= nil, "missing checkpoint tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "BERT checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "BERT checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "BERT checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local destination_device = target_state.buffer.device
        local value = source_state.buffer.device == destination_device and source or source:to(destination_device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function bert.config_from_hf(config)
    assert(type(config) == "table", "HF BERT config must be a table")
    assert(config.model_type == "bert", "expected a bert HuggingFace config")
    local position_embedding_type = config.position_embedding_type == nil and "absolute"
        or config.position_embedding_type
    assert(position_embedding_type == "absolute", "BERT only supports absolute position embeddings")
    local hidden_act = config.hidden_act == nil and "gelu" or config.hidden_act
    if hidden_act == "gelu_pytorch_tanh" then hidden_act = "gelu_new" end
    local num_labels = config.num_labels
    if num_labels == json.null then num_labels = nil end
    if num_labels ~= nil then num_labels = positive_integer(num_labels, "BERT num_labels") end
    assert(hidden_act == "relu" or hidden_act == "gelu" or hidden_act == "gelu_new"
        or hidden_act == "silu" or hidden_act == "tanh",
        "BERT hidden_act must be relu, gelu, gelu_new, silu, or tanh")
    local max_positions = positive_integer(config.max_position_embeddings, "BERT max_position_embeddings")
    local context = config.context == nil and max_positions
        or positive_integer(config.context, "BERT context")
    assert(context <= max_positions, "BERT context cannot exceed max_position_embeddings")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BERT dtype must be float32, float64, or bfloat16")
    local epsilon = config.layer_norm_eps == nil and 1e-12 or config.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "BERT layer_norm_eps must be positive and finite")
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "BERT initializer_range must be positive and finite")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "BERT architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "BERT architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        vocab_size = positive_integer(config.vocab_size, "BERT vocab_size"),
        hidden_size = positive_integer(config.hidden_size, "BERT hidden_size"),
        num_hidden_layers = positive_integer(config.num_hidden_layers, "BERT num_hidden_layers"),
        num_attention_heads = positive_integer(config.num_attention_heads, "BERT num_attention_heads"),
        intermediate_size = positive_integer(config.intermediate_size, "BERT intermediate_size"),
        max_position_embeddings = max_positions, context = context,
        type_vocab_size = config.type_vocab_size == nil and 2
            or positive_integer(config.type_vocab_size, "BERT type_vocab_size"),
        layer_norm_eps = epsilon, hidden_act = hidden_act,
        hidden_dropout_prob = dropout_value(config.hidden_dropout_prob, "BERT hidden_dropout_prob", 0.1),
        attention_probs_dropout_prob = dropout_value(config.attention_probs_dropout_prob,
            "BERT attention_probs_dropout_prob", 0.1),
        pad_token_id = optional_token_id(config.pad_token_id, "BERT pad_token_id"),
        bos_token_id = optional_token_id(config.bos_token_id, "BERT bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "BERT eos_token_id"),
        num_labels = num_labels, dtype = format, seed = config.seed,
        initializer_range = initializer_range, architectures = architectures,
    }
end

local function normalize_attention_mask(mask, batch, time, device, mask_dtype, name)
    local state = assert(tensor.state(mask), name .. " must be a tensor")
    assert(state.buffer.device == device, name .. " must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64" or state.buffer.dtype == "bool",
        name .. " must be float32, float64, or bool")
    local value = state.buffer.dtype == mask_dtype and mask or mask:cast(mask_dtype)
    local shape = state.shape
    if #shape == 2 then
        assert(shape[1] == batch and shape[2] == time,
            name .. " expects [batch, time] key-padding mask or [batch, time, time] pairwise mask")
        local valid = value:eq(0)
        local blocked = op("add", (1 - valid):reshape({ batch, time, 1 }), (1 - valid):reshape({ batch, 1, time }))
        return blocked
    elseif #shape == 3 then
        assert((shape[1] == batch or shape[1] == 1) and shape[2] == time and shape[3] == time,
            name .. " expects [batch, time, time] pairwise mask")
        return value
    elseif #shape == 4 then
        assert((shape[1] == batch or shape[1] == 1) and shape[2] == 1 and shape[3] == time and shape[4] == time,
            name .. " expects [batch, 1, time, time] or [batch, time, time]")
        return value:reshape({ shape[1], time, time })
    end
    error(name .. " must be 2D, 3D, or 4D", 0)
end

local function validate_sequence(value, width, max_positions, label)
    local state = tensor.state(value)
    assert(state and #state.shape == 3 and state.shape[1] > 0 and state.shape[2] > 0
        and state.shape[2] <= max_positions and state.shape[3] == width,
        ("%s expects [batch, time, %d] with positive batch and time within the context"):format(label, width))
    return state.shape[1], state.shape[2], state.buffer.device, state.buffer.dtype
end

local function embeddings_forward(self, ids, token_types, positions)
    local shape = ids:shape()
    local batch, time = shape[1], shape[2]
    assert(#shape == 2 and batch > 0 and time > 0, "BERT expects one-based token IDs shaped [batch, time]")
    assert(token_types:shape()[1] == batch and token_types:shape()[2] == time,
        "BERT token_type_ids must match input shape")
    assert(positions:shape()[1] == batch and positions:shape()[2] == time,
        "BERT position_ids must match input shape")
    local hidden = self.word_embeddings(ids) + self.position_embeddings(positions)
        + self.token_type_embeddings(token_types)
    hidden = self.norm(hidden)
    return self.dropout(hidden)
end

local function layer_forward(self, hidden, attention_mask, mask_dtype)
    local attended
    if self._dropout_probability > 0 then
        attended = self.attention(hidden, {
            attention_mask = attention_mask,
            dropout = function(weights) return self.prob_dropout(weights) end,
        })
    else
        attended = self.attention(hidden, { attention_mask = attention_mask })
    end
    hidden = self.attention_norm(hidden + self.attention_dropout(attended))
    local feed = self.fc2(self.activate(self.fc1(hidden)))
    return self.output_norm(hidden + self.output_dropout(feed))
end

local function encoder_forward(self, hidden, attention_mask, mask_dtype)
    for index = 1, #self.layers do
        hidden = self.layers[index](hidden, attention_mask, mask_dtype)
    end
    return hidden
end

local function pooler_forward(self, hidden)
    local first = hidden:select(2, 1)
    return nn.tanh(self.dense(first))
end

local function model_forward(self, ids, options)
    local config = self._config
    local shape = ids:shape()
    assert(#shape == 2 and shape[1] > 0 and shape[2] > 0, "BERT expects one-based token IDs shaped [batch, time]")
    local batch, time = shape[1], shape[2]
    assert(time <= config.context, "BERT sequence exceeds the model context")
    local state = tensor.state(ids)
    assert(state and state.buffer.device == self.embeddings.word_embeddings.weight:device(),
        "BERT input IDs must be on the model device")
    local state_dtype = state.buffer.dtype
    assert(state_dtype == "int32" or state_dtype == "int64",
        "BERT input IDs must be int32 or int64")
    local attention_mask, token_types, position_ids
    if options ~= nil then
        assert(type(options) == "table", "BERT forward options must be a table")
        for key in pairs(options) do
            assert(key == "attention_mask" or key == "token_type_ids" or key == "position_ids",
                "unknown BERT forward option: " .. tostring(key))
        end
        attention_mask = options.attention_mask
        token_types = options.token_type_ids
        position_ids = options.position_ids
    end
    if token_types == nil then
        token_types = self.default_token_type_ids:slice(2, 1, time):expand({ batch, time })
    else
        local tstate = tensor.state(token_types)
        assert(tstate and tstate.buffer.device == state.buffer.device
            and (tstate.buffer.dtype == "int32" or tstate.buffer.dtype == "int64"),
            "BERT token_type_ids must be an int32 or int64 tensor on the input device")
        assert(#tstate.shape == 2 and tstate.shape[1] == batch and tstate.shape[2] == time,
            "BERT token_type_ids must have shape [batch, time]")
    end
    if position_ids == nil then
        position_ids = self.position_ids:slice(2, 1, time):expand({ batch, time })
    else
        local pstate = tensor.state(position_ids)
        assert(pstate and pstate.buffer.device == state.buffer.device
            and (pstate.buffer.dtype == "int32" or pstate.buffer.dtype == "int64"),
            "BERT position_ids must be an int32 or int64 tensor on the input device")
        assert(#pstate.shape == 2 and pstate.shape[1] == batch and pstate.shape[2] == time,
            "BERT position_ids must have shape [batch, time]")
    end
    local hidden = self.embeddings(ids, token_types, position_ids)
    local model_dtype = config.dtype
    local mask_dtype = model_dtype == "bfloat16" and "float32" or model_dtype
    local block
    if attention_mask ~= nil then
        block = normalize_attention_mask(attention_mask, batch, time, state.buffer.device, mask_dtype,
            "BERT attention_mask")
    end
    hidden = self.encoder(hidden, block, mask_dtype)
    local sequence = hidden
    local pooled = self.pooler(sequence)
    return sequence, pooled
end

function bert.new(config, device)
    assert(type(config) == "table", "BERT config must be a table")
    local fields = { vocab_size = true, hidden_size = true, num_hidden_layers = true,
        num_attention_heads = true, intermediate_size = true, max_position_embeddings = true,
        context = true, type_vocab_size = true, layer_norm_eps = true, hidden_act = true,
        hidden_dropout_prob = true, attention_probs_dropout_prob = true, pad_token_id = true,
        bos_token_id = true, eos_token_id = true, num_labels = true, dtype = true, seed = true,
        initializer_range = true, architectures = true }
    binding.options(config, fields, "BERT")
    local vocab_size = positive_integer(config.vocab_size, "BERT vocab_size")
    local width = positive_integer(config.hidden_size, "BERT hidden_size")
    local layers_count = positive_integer(config.num_hidden_layers, "BERT num_hidden_layers")
    local heads = positive_integer(config.num_attention_heads, "BERT num_attention_heads")
    local intermediate = positive_integer(config.intermediate_size, "BERT intermediate_size")
    local max_positions = positive_integer(config.max_position_embeddings, "BERT max_position_embeddings")
    local context = config.context == nil and max_positions or positive_integer(config.context, "BERT context")
    assert(context <= max_positions, "BERT context cannot exceed max_position_embeddings")
    local num_labels = config.num_labels
    if num_labels ~= nil then num_labels = positive_integer(num_labels, "BERT num_labels") end
    assert(width % heads == 0, "BERT hidden_size must be divisible by num_attention_heads")
    local type_vocab_size = config.type_vocab_size == nil and 2
        or positive_integer(config.type_vocab_size, "BERT type_vocab_size")
    local epsilon = config.layer_norm_eps == nil and 1e-12 or config.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "BERT layer_norm_eps must be positive and finite")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "BERT dtype must be float32, float64, or bfloat16")
    local activation_name = config.hidden_act or "gelu"
    local act = activation_module(activation_name)
    local hidden_dropout = dropout_value(config.hidden_dropout_prob, "BERT hidden_dropout_prob", 0.1)
    local attention_dropout = dropout_value(config.attention_probs_dropout_prob,
        "BERT attention_probs_dropout_prob", 0.1)
    local seed = config.seed == nil and 1 or positive_integer(config.seed, "BERT seed")
    local padding_index = config.pad_token_id == 0 and 0 or nil

    local model = Module(model_forward)
    local embeddings = Module(embeddings_forward)
    embeddings:register_module("word_embeddings", nn.Embedding(vocab_size, width,
        { seed = seed + 1, device = device, dtype = format, padding_index = padding_index }))
    embeddings:register_module("position_embeddings", nn.Embedding(max_positions, width,
        { seed = seed + 2, device = device, dtype = format }))
    embeddings:register_module("token_type_embeddings", nn.Embedding(type_vocab_size, width,
        { seed = seed + 3, device = device, dtype = format }))
    embeddings:register_module("norm", nn.LayerNorm(width, { epsilon = epsilon, device = device, dtype = format }))
    embeddings:register_module("dropout", nn.Dropout(hidden_dropout, { seed = seed + 4 }))
    model:register_module("embeddings", embeddings)

    local layers = nn.ModuleList()
    for index = 1, layers_count do
        local layer = Module(layer_forward)
        local attention = nn.Attention(width, { heads = heads, context = context, causal = false,
            device = device, dtype = format, seed = seed + 20 + index * 10 })
        layer:register_module("attention", attention)
        layer:register_module("attention_norm", nn.LayerNorm(width,
            { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("attention_dropout", nn.Dropout(hidden_dropout, { seed = seed + 30 + index }))
        layer:register_module("prob_dropout", nn.Dropout(attention_dropout, { seed = seed + 40 + index }))
        layer:register_module("fc1", nn.Linear(width, intermediate,
            { seed = seed + 50 + index, device = device, dtype = format }))
        layer:register_module("fc2", nn.Linear(intermediate, width,
            { seed = seed + 60 + index, device = device, dtype = format }))
        layer:register_module("output_norm", nn.LayerNorm(width,
            { epsilon = epsilon, device = device, dtype = format }))
        layer:register_module("output_dropout", nn.Dropout(hidden_dropout, { seed = seed + 70 + index }))
        layer.activate = act
        layer._dropout_probability = attention_dropout
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    model:register_module("encoder", Module(encoder_forward):register_module("layers", layers))
    local pooler = Module(pooler_forward)
    pooler:register_module("dense", nn.Linear(width, width,
        { seed = seed + 80, device = device, dtype = format }))
    model:register_module("pooler", pooler)
    model:register_buffer("position_ids",
        sm.arange(1, max_positions + 1, { device = device, dtype = "int32" }):reshape({ 1, max_positions }),
        { persistent = false })
    model:register_buffer("default_token_type_ids",
        sm.ones({ 1, max_positions }, { device = device, dtype = "int32" }), { persistent = false })
    model._config = {
        vocab_size = vocab_size, hidden_size = width, num_hidden_layers = layers_count,
        num_attention_heads = heads, intermediate_size = intermediate,
        max_position_embeddings = max_positions, context = context, type_vocab_size = type_vocab_size,
        layer_norm_eps = epsilon, hidden_act = activation_name,
        hidden_dropout_prob = hidden_dropout, attention_probs_dropout_prob = attention_dropout,
        pad_token_id = config.pad_token_id, bos_token_id = config.bos_token_id,
        eos_token_id = config.eos_token_id, num_labels = num_labels, dtype = format, seed = seed,
        initializer_range = config.initializer_range, architectures = config.architectures,
    }
    rawset(model, "config", model._config)
    model.context = context
    rawset(model, "_layers", layers)
    return model
end

local function mlm_transform(self, hidden)
    local value = self.dense(hidden)
    value = self.transform_activate(value)
    return self.norm(value)
end

function bert.new_mlm(config, device)
    local base = bert.new(config, device)
    local info = base.config
    local format, seed, width, vocab = info.dtype, info.seed or 1, info.hidden_size, info.vocab_size
    local mlm = Module(function(self, ids, options)
        local sequence = self.bert(ids, options)
        local transformed = self.transform(sequence)
        local logits = self.decoder(transformed) + self.predictions_bias
        return logits, sequence
    end)
    local transform = Module(mlm_transform)
    transform:register_module("dense", nn.Linear(width, width,
        { seed = seed + 90, device = device, dtype = format }))
    transform:register_module("norm", nn.LayerNorm(width,
        { epsilon = info.layer_norm_eps, device = device, dtype = format }))
    transform.transform_activate = activation_module(info.hidden_act)
    mlm:register_module("bert", base)
    mlm:register_module("transform", transform)
    local decoder = Module(function(self, hidden)
        return hidden:matmul(self.weight:transpose(1, 2))
    end)
    decoder:register_parameter("weight", base.embeddings.word_embeddings.weight)
    mlm:register_module("decoder", decoder)
    mlm:register_parameter("predictions_bias",
        tensor.full({ vocab }, 0, { device = device, dtype = format }):requires_grad_())
    rawset(mlm, "_mlm", true)
    rawset(mlm, "config", info)
    mlm.context = base.context
    return mlm
end

function bert.new_for_sequence_classification(config, device)
    assert(type(config) == "table", "BERT config must be a table")
    local base = bert.new(config, device)
    local info = base.config
    local num_labels = positive_integer(config.num_labels or 2, "BERT num_labels")
    info.num_labels = num_labels
    local format, seed, width = info.dtype, info.seed or 1, info.hidden_size
    local classifier = Module(function(self, ids, options)
        local _, pooled = self.bert(ids, options)
        local dropped = self.dropout(pooled)
        return self.classifier(dropped), pooled
    end)
    classifier:register_module("bert", base)
    classifier:register_module("dropout", nn.Dropout(info.hidden_dropout_prob, { seed = seed + 95 }))
    classifier:register_module("classifier", nn.Linear(width, num_labels,
        { seed = seed + 100, device = device, dtype = format }))
    rawset(classifier, "_sequence_classification", true)
    rawset(classifier, "config", info)
    classifier.context = base.context
    return classifier
end

function bert.new_for_token_classification(config, device)
    assert(type(config) == "table", "BERT config must be a table")
    local base = bert.new(config, device)
    local info = base.config
    local num_labels = positive_integer(config.num_labels or 2, "BERT num_labels")
    info.num_labels = num_labels
    local format, seed, width = info.dtype, info.seed or 1, info.hidden_size
    local classifier = Module(function(self, ids, options)
        local sequence = self.bert(ids, options)
        local dropped = self.dropout(sequence)
        return self.classifier(dropped), sequence
    end)
    classifier:register_module("bert", base)
    classifier:register_module("dropout", nn.Dropout(info.hidden_dropout_prob, { seed = seed + 96 }))
    classifier:register_module("classifier", nn.Linear(width, num_labels,
        { seed = seed + 101, device = device, dtype = format }))
    rawset(classifier, "_token_classification", true)
    rawset(classifier, "config", info)
    classifier.context = base.context
    return classifier
end

function bert.new_for_question_answering(config, device)
    assert(type(config) == "table", "BERT config must be a table")
    local base = bert.new(config, device)
    local info = base.config
    local format, seed, width = info.dtype, info.seed or 1, info.hidden_size
    local model = Module(function(self, ids, options)
        local sequence = self.bert(ids, options)
        local dropped = self.dropout(sequence)
        local logits = self.qa_outputs(dropped)
        return logits:select(3, 1), logits:select(3, 2)
    end)
    model:register_module("bert", base)
    model:register_module("dropout", nn.Dropout(info.hidden_dropout_prob, { seed = seed + 97 }))
    model:register_module("qa_outputs", nn.Linear(width, 2,
        { seed = seed + 102, device = device, dtype = format }))
    rawset(model, "_question_answering", true)
    rawset(model, "config", info)
    model.context = base.context
    return model
end

function bert.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a BERT model")
    if model._sequence_classification or model._token_classification or model._question_answering then
        local tensors = {}
        local base = bert.hf_tensors(model.bert)
        for key, value in pairs(base) do tensors["bert." .. key] = value end
        local module_name = model._question_answering and "qa_outputs" or "classifier"
        tensors[module_name .. ".weight"] = model[module_name].weight:detach()
        tensors[module_name .. ".bias"] = model[module_name].bias:detach()
        return tensors
    end
    if model._mlm then
        local tensors = {}
        local base = bert.hf_tensors(model.bert)
        for key, value in pairs(base) do tensors["bert." .. key] = value end
        local transform = model.transform
        tensors["cls.predictions.transform.dense.weight"] = transform.dense.weight:detach()
        tensors["cls.predictions.transform.dense.bias"] = transform.dense.bias:detach()
        tensors["cls.predictions.transform.LayerNorm.weight"] = transform.norm.weight:detach()
        tensors["cls.predictions.transform.LayerNorm.bias"] = transform.norm.bias:detach()
        tensors["cls.predictions.bias"] = model.predictions_bias:detach()
        tensors["cls.predictions.decoder.weight"] = model.bert.embeddings.word_embeddings.weight:detach()
        return tensors
    end
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    local embeddings = model.embeddings
    put("embeddings.word_embeddings.weight", embeddings.word_embeddings.weight)
    put("embeddings.position_embeddings.weight", embeddings.position_embeddings.weight)
    put("embeddings.token_type_embeddings.weight", embeddings.token_type_embeddings.weight)
    put("embeddings.LayerNorm.weight", embeddings.norm.weight)
    put("embeddings.LayerNorm.bias", embeddings.norm.bias)
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "encoder.layer." .. (index - 1)
        put(prefix .. ".attention.self.query.weight", layer.attention.qkv.weight:slice(1, 1, config.hidden_size))
        put(prefix .. ".attention.self.key.weight",
            layer.attention.qkv.weight:slice(1, config.hidden_size + 1, 2 * config.hidden_size))
        put(prefix .. ".attention.self.value.weight",
            layer.attention.qkv.weight:slice(1, 2 * config.hidden_size + 1, 3 * config.hidden_size))
        put(prefix .. ".attention.self.query.bias", layer.attention.qkv.bias:slice(1, 1, config.hidden_size))
        put(prefix .. ".attention.self.key.bias",
            layer.attention.qkv.bias:slice(1, config.hidden_size + 1, 2 * config.hidden_size))
        put(prefix .. ".attention.self.value.bias",
            layer.attention.qkv.bias:slice(1, 2 * config.hidden_size + 1, 3 * config.hidden_size))
        put(prefix .. ".attention.output.dense.weight", layer.attention.project.weight)
        put(prefix .. ".attention.output.dense.bias", layer.attention.project.bias)
        put(prefix .. ".attention.output.LayerNorm.weight", layer.attention_norm.weight)
        put(prefix .. ".attention.output.LayerNorm.bias", layer.attention_norm.bias)
        put(prefix .. ".intermediate.dense.weight", layer.fc1.weight)
        put(prefix .. ".intermediate.dense.bias", layer.fc1.bias)
        put(prefix .. ".output.dense.weight", layer.fc2.weight)
        put(prefix .. ".output.dense.bias", layer.fc2.bias)
        put(prefix .. ".output.LayerNorm.weight", layer.output_norm.weight)
        put(prefix .. ".output.LayerNorm.bias", layer.output_norm.bias)
    end
    put("pooler.dense.weight", model.pooler.dense.weight)
    put("pooler.dense.bias", model.pooler.dense.bias)
    return tensors
end

function bert.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a BERT model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "BERT weights must be a tensor table or Safetensors path")
    if model._sequence_classification or model._token_classification or model._question_answering then
        local module_name = model._question_answering and "qa_outputs" or "classifier"
        local base_tensors, classifier_tensors = {}, {}
        for key, value in pairs(tensors) do
            if key:sub(1, 5) == "bert." then
                local name = key:sub(6)
                assert(base_tensors[name] == nil, "duplicate BERT checkpoint tensor: " .. name)
                base_tensors[name] = value
            elseif key == module_name .. ".weight" or key == module_name .. ".bias" then
                assert(classifier_tensors[key] == nil, "duplicate BERT checkpoint tensor: " .. key)
                classifier_tensors[key] = value
            else
                error("unexpected HF BERT tensor: " .. tostring(key), 0)
            end
        end
        bert.load_hf_weights(model.bert, base_tensors)
        for _, suffix in ipairs({ "weight", "bias" }) do
            local key = module_name .. "." .. suffix
            copy_parameter(model[module_name][suffix], assert(classifier_tensors[key],
                "missing HF BERT tensor: " .. key), key)
        end
        return model
    end
    if model._mlm then
        local base_tensors, cls_tensors = {}, {}
        for key, value in pairs(tensors) do
            if key:sub(1, 4) == "cls." then
                assert(cls_tensors[key] == nil, "duplicate BERT checkpoint tensor: " .. key)
                cls_tensors[key] = value
            else
                local name = key
                if name:sub(1, 5) == "bert." then name = name:sub(6) end
                assert(base_tensors[name] == nil, "duplicate BERT checkpoint tensor: " .. name)
                base_tensors[name] = value
            end
        end
        bert.load_hf_weights(model.bert, base_tensors)
        local used = {}
        local function take(key)
            local value = assert(cls_tensors[key], "missing HF BERT tensor: " .. key)
            used[key] = true
            return value
        end
        local transform = model.transform
        copy_parameter(transform.dense.weight, take("cls.predictions.transform.dense.weight"),
            "cls.predictions.transform.dense.weight")
        copy_parameter(transform.dense.bias, take("cls.predictions.transform.dense.bias"),
            "cls.predictions.transform.dense.bias")
        copy_parameter(transform.norm.weight, take("cls.predictions.transform.LayerNorm.weight"),
            "cls.predictions.transform.LayerNorm.weight")
        copy_parameter(transform.norm.bias, take("cls.predictions.transform.LayerNorm.bias"),
            "cls.predictions.transform.LayerNorm.bias")
        copy_parameter(model.predictions_bias, take("cls.predictions.bias"), "cls.predictions.bias")
        if cls_tensors["cls.predictions.decoder.weight"] ~= nil then
            local decoder_weight = take("cls.predictions.decoder.weight")
            local state = assert(tensor.state(decoder_weight), "invalid BERT decoder weight")
            local expected = tensor.state(model.bert.embeddings.word_embeddings.weight)
            assert(#state.shape == #expected.shape, "BERT decoder weight shape mismatch")
            for axis = 1, #state.shape do
                assert(state.shape[axis] == expected.shape[axis], "BERT decoder weight shape mismatch")
            end
        end
        for key in pairs(cls_tensors) do
            assert(used[key], "unexpected HF BERT tensor: " .. tostring(key))
        end
        return model
    end
    local normalized = {}
    for key, value in pairs(tensors) do
        local name = key
        if name:sub(1, 5) == "bert." then name = name:sub(6) end
        assert(normalized[name] == nil, "duplicate BERT checkpoint tensor: " .. name)
        normalized[name] = value
    end
    local used = {}
    local function take(key)
        local value = assert(normalized[key], "missing HF BERT tensor: " .. key)
        used[key] = true
        return value
    end
    local embeddings = model.embeddings
    copy_parameter(embeddings.word_embeddings.weight, take("embeddings.word_embeddings.weight"),
        "embeddings.word_embeddings.weight")
    copy_parameter(embeddings.position_embeddings.weight, take("embeddings.position_embeddings.weight"),
        "embeddings.position_embeddings.weight")
    copy_parameter(embeddings.token_type_embeddings.weight, take("embeddings.token_type_embeddings.weight"),
        "embeddings.token_type_embeddings.weight")
    copy_parameter(embeddings.norm.weight, take("embeddings.LayerNorm.weight"), "embeddings.LayerNorm.weight")
    copy_parameter(embeddings.norm.bias, take("embeddings.LayerNorm.bias"), "embeddings.LayerNorm.bias")
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "encoder.layer." .. (index - 1)
        local q = take(prefix .. ".attention.self.query.weight")
        local k = take(prefix .. ".attention.self.key.weight")
        local v = take(prefix .. ".attention.self.value.weight")
        local qb = take(prefix .. ".attention.self.query.bias")
        local kb = take(prefix .. ".attention.self.key.bias")
        local vb = take(prefix .. ".attention.self.value.bias")
        sm.no_grad(function()
            local combined = sm.concat({ q:to(model.embeddings.word_embeddings.weight:device()),
                k:to(model.embeddings.word_embeddings.weight:device()),
                v:to(model.embeddings.word_embeddings.weight:device()) }, 1)
            copy_parameter(layer.attention.qkv.weight, combined, prefix .. ".attention.self.qkv.weight")
            local biases = sm.concat({ qb:to(model.embeddings.word_embeddings.weight:device()),
                kb:to(model.embeddings.word_embeddings.weight:device()),
                vb:to(model.embeddings.word_embeddings.weight:device()) }, 1)
            copy_parameter(layer.attention.qkv.bias, biases, prefix .. ".attention.self.qkv.bias")
        end)
        copy_parameter(layer.attention.project.weight, take(prefix .. ".attention.output.dense.weight"),
            prefix .. ".attention.output.dense.weight")
        copy_parameter(layer.attention.project.bias, take(prefix .. ".attention.output.dense.bias"),
            prefix .. ".attention.output.dense.bias")
        copy_parameter(layer.attention_norm.weight, take(prefix .. ".attention.output.LayerNorm.weight"),
            prefix .. ".attention.output.LayerNorm.weight")
        copy_parameter(layer.attention_norm.bias, take(prefix .. ".attention.output.LayerNorm.bias"),
            prefix .. ".attention.output.LayerNorm.bias")
        copy_parameter(layer.fc1.weight, take(prefix .. ".intermediate.dense.weight"),
            prefix .. ".intermediate.dense.weight")
        copy_parameter(layer.fc1.bias, take(prefix .. ".intermediate.dense.bias"),
            prefix .. ".intermediate.dense.bias")
        copy_parameter(layer.fc2.weight, take(prefix .. ".output.dense.weight"),
            prefix .. ".output.dense.weight")
        copy_parameter(layer.fc2.bias, take(prefix .. ".output.dense.bias"),
            prefix .. ".output.dense.bias")
        copy_parameter(layer.output_norm.weight, take(prefix .. ".output.LayerNorm.weight"),
            prefix .. ".output.LayerNorm.weight")
        copy_parameter(layer.output_norm.bias, take(prefix .. ".output.LayerNorm.bias"),
            prefix .. ".output.LayerNorm.bias")
    end
    copy_parameter(model.pooler.dense.weight, take("pooler.dense.weight"), "pooler.dense.weight")
    copy_parameter(model.pooler.dense.bias, take("pooler.dense.bias"), "pooler.dense.bias")
    for key in pairs(normalized) do
        assert(used[key], "unexpected HF BERT tensor: " .. tostring(key))
    end
    return model
end

function bert.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "BERT directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "BERT save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown BERT save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a BERT model")
    local tensors = bert.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "BERT save_pretrained weights must be a nonempty path")
    local weight_path = files.destination(directory .. "/" .. weights)
    local config_path = files.destination(directory .. "/config.json")
    assert(weight_path ~= config_path, "BERT weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "BERT output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local config_copy = {}
    for key, value in pairs(config) do config_copy[key] = value end
    if model._mlm then
        config_copy.architectures = { "BertForMaskedLM" }
    elseif model._sequence_classification then
        config_copy.architectures = { "BertForSequenceClassification" }
        config_copy.num_labels = config.num_labels
    elseif model._token_classification then
        config_copy.architectures = { "BertForTokenClassification" }
        config_copy.num_labels = config.num_labels
    elseif model._question_answering then
        config_copy.architectures = { "BertForQuestionAnswering" }
    else
        config_copy.architectures = { "BertModel" }
    end
    config_copy.model_type = "bert"
    config_copy.torch_dtype = config_copy.dtype
    config_copy.dtype = nil
    config_copy.seed = nil
    config_copy.context = config.context
    config_copy.position_embedding_type = "absolute"
    config_copy.max_position_embeddings = config.max_position_embeddings
    config_copy.num_hidden_layers = config.num_hidden_layers
    config_copy.num_attention_heads = config.num_attention_heads
    config_copy.intermediate_size = config.intermediate_size
    config_copy.layer_norm_eps = config.layer_norm_eps
    config_copy.hidden_act = config.hidden_act
    config_copy.hidden_dropout_prob = config.hidden_dropout_prob
    config_copy.attention_probs_dropout_prob = config.attention_probs_dropout_prob
    local content = json.encode(config_copy) .. "\n"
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
    return directory .. "/" .. weights
end

local function load_pretrained(directory, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "BERT from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype"
            or key == "mlm" or key == "sequence_classification" or key == "token_classification"
            or key == "question_answering", "unknown BERT from_pretrained option: " .. tostring(key))
    end
    assert(options.mlm == nil or type(options.mlm) == "boolean", "BERT mlm must be a boolean")
    assert(options.sequence_classification == nil or type(options.sequence_classification) == "boolean",
        "BERT sequence_classification must be a boolean")
    assert(options.token_classification == nil or type(options.token_classification) == "boolean",
        "BERT token_classification must be a boolean")
    assert(options.question_answering == nil or type(options.question_answering) == "boolean",
        "BERT question_answering must be a boolean")
    local config = bert.config_from_hf(json.decode(read_file(directory .. "/config.json")))
    if options.context ~= nil then
        assert(positive_integer(options.context, "BERT context") <= config.max_position_embeddings,
            "BERT context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "BERT dtype must be float32, float64, or bfloat16")
        config.dtype = options.dtype
    end
    local weights = options.weights
    if weights == nil then
        for _, candidate in ipairs({ "model.safetensors", "model.safetensors.index.json",
            "engine.safetensors", "engine.safetensors.index.json" }) do
            local path = directory .. "/" .. candidate
            local file = io.open(path, "rb")
            if file ~= nil then
                file:close()
                weights = candidate
                break
            end
        end
        assert(weights ~= nil, "BERT weights not found in " .. directory)
    end
    local path = directory .. "/" .. weights
    local file = assert(io.open(path, "rb"), "cannot read BERT weights: " .. path)
    file:close()
    local is_mlm = options.mlm == true
    local is_sequence_classification = options.sequence_classification == true
    local is_token_classification = options.token_classification == true
    local is_question_answering = options.question_answering == true
    if config.architectures ~= nil then
        for _, name in ipairs(config.architectures) do
            if options.mlm == nil and name == "BertForMaskedLM" then is_mlm = true end
            if options.sequence_classification == nil and name == "BertForSequenceClassification" then
                is_sequence_classification = true
            end
            if options.token_classification == nil and name == "BertForTokenClassification" then
                is_token_classification = true
            end
            if options.question_answering == nil and name == "BertForQuestionAnswering" then
                is_question_answering = true
            end
        end
    end
    local selected = (is_mlm and 1 or 0) + (is_sequence_classification and 1 or 0)
        + (is_token_classification and 1 or 0) + (is_question_answering and 1 or 0)
    assert(selected <= 1,
        "BERT checkpoint architecture cannot combine masked LM, sequence classification, token classification, and question answering")
    local model
    if is_mlm then model = bert.new_mlm(config, options.device)
    elseif is_sequence_classification then model = bert.new_for_sequence_classification(config, options.device)
    elseif is_token_classification then model = bert.new_for_token_classification(config, options.device)
    elseif is_question_answering then model = bert.new_for_question_answering(config, options.device)
    else model = bert.new(config, options.device) end
    return bert.load_hf_weights(model, path)
end

function bert.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "BERT directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return bert
