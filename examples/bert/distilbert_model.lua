-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal DistilBERT encoder and sequence-classification adapter with
-- HuggingFace DistilBERT config/state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_distilbert.py /
-- configuration_distilbert.py.

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local binding = require("snowmoon.nn.parameter_binding")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local op = require("snowmoon.ops.registry").call
local softmax = require("snowmoon.ops.composites.softmax").softmax
local tensor = require("snowmoon.core.tensor")

local distilbert = {}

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
    local file = assert(io.open(path, "rb"), "cannot read DistilBERT file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function activation_module(name)
    if name == "relu" then return nn.relu end
    if name == "gelu" then return function(value) return nn.gelu(value, "none") end end
    if name == "gelu_new" or name == "gelu_pytorch_tanh" then
        return function(value) return nn.gelu(value) end
    end
    if name == "silu" then return nn.silu end
    error("unsupported DistilBERT activation: " .. tostring(name), 2)
end

local function copy_parameter(target, source, label)
    assert(source ~= nil, "missing checkpoint tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "DistilBERT checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "DistilBERT checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "DistilBERT checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local destination_device = target_state.buffer.device
        local value = source_state.buffer.device == destination_device and source or source:to(destination_device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function distilbert.config_from_hf(config)
    assert(type(config) == "table", "HF DistilBERT config must be a table")
    assert(config.model_type == "distilbert", "expected a distilbert HuggingFace config")
    local dim = config.dim ~= nil and config.dim or config.hidden_size
    local hidden_dim = config.hidden_dim ~= nil and config.hidden_dim or config.intermediate_size
    local layers = config.n_layers ~= nil and config.n_layers or config.num_hidden_layers
    local heads = config.n_heads ~= nil and config.n_heads or config.num_attention_heads
    local activation = config.activation == nil and "gelu" or config.activation
    if activation == "gelu_pytorch_tanh" then activation = "gelu_new" end
    assert(activation == "relu" or activation == "gelu" or activation == "gelu_new"
        or activation == "silu", "DistilBERT activation must be relu, gelu, gelu_new, or silu")
    local sinusoidal = config.sinusoidal_pos_embds
    if sinusoidal == nil or sinusoidal == json.null then sinusoidal = false end
    assert(type(sinusoidal) == "boolean", "DistilBERT sinusoidal_pos_embds must be a boolean")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "DistilBERT dtype must be float32, float64, or bfloat16")
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "DistilBERT initializer_range must be positive and finite")
    local max_positions = positive_integer(config.max_position_embeddings, "DistilBERT max_position_embeddings")
    local context = config.context == nil and max_positions
        or positive_integer(config.context, "DistilBERT context")
    assert(context <= max_positions, "DistilBERT context cannot exceed max_position_embeddings")
    local num_labels = config.num_labels
    if num_labels == json.null then num_labels = nil end
    if num_labels ~= nil then num_labels = positive_integer(num_labels, "DistilBERT num_labels") end
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "DistilBERT architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "",
                "DistilBERT architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        vocab_size = positive_integer(config.vocab_size, "DistilBERT vocab_size"),
        hidden_size = positive_integer(dim, "DistilBERT dim"),
        num_hidden_layers = positive_integer(layers, "DistilBERT n_layers"),
        num_attention_heads = positive_integer(heads, "DistilBERT n_heads"),
        intermediate_size = positive_integer(hidden_dim, "DistilBERT hidden_dim"),
        max_position_embeddings = max_positions, context = context,
        sinusoidal_pos_embds = sinusoidal,
        dropout = dropout_value(config.dropout, "DistilBERT dropout", 0.1),
        attention_dropout = dropout_value(config.attention_dropout, "DistilBERT attention_dropout", 0.1),
        qa_dropout = dropout_value(config.qa_dropout, "DistilBERT qa_dropout", 0.1),
        seq_classif_dropout = dropout_value(config.seq_classif_dropout,
            "DistilBERT seq_classif_dropout", 0.2),
        activation = activation, pad_token_id = optional_token_id(config.pad_token_id,
            "DistilBERT pad_token_id"),
        bos_token_id = optional_token_id(config.bos_token_id, "DistilBERT bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "DistilBERT eos_token_id"),
        num_labels = num_labels, dtype = format, seed = config.seed,
        initializer_range = initializer_range, architectures = architectures,
    }
end

local function normalize_attention_mask(mask, batch, heads, time, device, format)
    local state = assert(tensor.state(mask), "DistilBERT attention_mask must be a tensor")
    assert(state.buffer.device == device, "DistilBERT attention_mask must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64" or state.buffer.dtype == "bool",
        "DistilBERT attention_mask must be float32, float64, or bool")
    local value = state.buffer.dtype == format and mask or mask:cast(format)
    local shape = state.shape
    if #shape == 2 then
        assert(shape[1] == batch and shape[2] == time,
            "DistilBERT attention_mask expects [batch, time] key-padding mask or [batch, query, time] mask")
        return value:reshape({ batch, 1, 1, time })
    elseif #shape == 3 then
        assert((shape[1] == batch or shape[1] == 1) and shape[2] == time and shape[3] == time,
            "DistilBERT attention_mask expects [batch, query, time] mask")
        return value:reshape({ shape[1], 1, time, time })
    elseif #shape == 4 then
        assert((shape[1] == batch or shape[1] == 1) and (shape[2] == 1 or shape[2] == heads)
            and shape[3] == time and shape[4] == time,
            "DistilBERT attention_mask expects [batch, head_dim, query, time] mask")
        return value
    end
    error("DistilBERT attention_mask must be 2D, 3D, or 4D", 0)
end

local function embeddings_forward(self, ids)
    local shape = ids:shape()
    local batch, time = shape[1], shape[2]
    local positions = self.position_ids:slice(2, 1, time):expand({ batch, time })
    local hidden = self.word_embeddings(ids) + self.position_embeddings(positions)
    hidden = self.norm(hidden)
    return self.dropout(hidden)
end

local function attention_forward(self, hidden, mask)
    local shape = hidden:shape()
    local batch, time = shape[1], shape[2]
    local heads, depth = self._heads, self._depth
    local query = self.q_lin(hidden):reshape({ batch, time, heads, depth }):transpose(2, 3)
    local key = self.k_lin(hidden):reshape({ batch, time, heads, depth }):transpose(2, 3)
    local value = self.v_lin(hidden):reshape({ batch, time, heads, depth }):transpose(2, 3)
    local scores = op("mul", op("matmul", query, op("transpose", key, 3, 4)), 1 / math.sqrt(depth))
    local weights
    if mask ~= nil then
        local format = hidden:dtype()
        local allowed = op("cast", mask:eq(0), format)
        local rows = op("lt", 0, op("sum", allowed, 4, true))
        local negative = op("sub", op("mul", scores, 0), math.huge)
        local selected = op("where", allowed, scores, negative)
        local safe = op("where", rows, selected, 0)
        weights = op("where", rows, softmax(safe, 4), 0)
    else
        weights = softmax(scores, 4)
    end
    if self._dropout_probability > 0 then weights = self.prob_dropout(weights) end
    local context = op("matmul", weights, value):transpose(2, 3):contiguous()
        :reshape({ batch, time, heads * depth })
    return self.out_lin(context)
end

local function ffn_forward(self, hidden)
    local value = self.lin1(hidden)
    value = self.activate(value)
    value = self.lin2(value)
    return self.dropout(value)
end

local function layer_forward(self, hidden, mask)
    local attended = self.attention(hidden, mask)
    hidden = self.sa_layer_norm(hidden + attended)
    local feed = self.ffn(hidden)
    return self.output_layer_norm(hidden + feed)
end

local function transformer_forward(self, hidden, mask)
    for index = 1, #self.layers do hidden = self.layers[index](hidden, mask) end
    return hidden
end

local function model_forward(self, ids, options)
    local config = self._config
    local shape = ids:shape()
    assert(#shape == 2 and shape[1] > 0 and shape[2] > 0,
        "DistilBERT expects one-based token IDs shaped [batch, time]")
    local batch, time = shape[1], shape[2]
    assert(time <= config.context, "DistilBERT sequence exceeds the model context")
    local state = tensor.state(ids)
    assert(state and state.buffer.device == self.embeddings.word_embeddings.weight:device(),
        "DistilBERT input IDs must be on the model device")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        "DistilBERT input IDs must be int32 or int64")
    local mask
    if options ~= nil then
        assert(type(options) == "table", "DistilBERT forward options must be a table")
        for key in pairs(options) do
            assert(key == "attention_mask", "unknown DistilBERT forward option: " .. tostring(key))
        end
        if options.attention_mask ~= nil then
            local format = config.dtype == "bfloat16" and "float32" or config.dtype
            mask = normalize_attention_mask(options.attention_mask, batch,
                config.num_attention_heads, time, state.buffer.device, format)
        end
    end
    local hidden = self.embeddings(ids)
    hidden = self.transformer(hidden, mask)
    return hidden
end

local function sinusoidal_values(max_positions, width, device, format)
    local data = {}
    for position = 0, max_positions - 1 do
        for index = 0, width / 2 - 1 do
            local angle = position / (10000 ^ (2 * index / width))
            data[position * width + 2 * index + 1] = math.sin(angle)
            data[position * width + 2 * index + 2] = math.cos(angle)
        end
    end
    return tensor.new(data, { max_positions, width }, { device = device, dtype = format })
end

function distilbert.new(config, device)
    assert(type(config) == "table", "DistilBERT config must be a table")
    local fields = { vocab_size = true, hidden_size = true, num_hidden_layers = true,
        num_attention_heads = true, intermediate_size = true, max_position_embeddings = true,
        context = true, sinusoidal_pos_embds = true, dropout = true, attention_dropout = true,
        qa_dropout = true, seq_classif_dropout = true, activation = true, pad_token_id = true,
        bos_token_id = true, eos_token_id = true, num_labels = true, dtype = true, seed = true,
        initializer_range = true, architectures = true }
    binding.options(config, fields, "DistilBERT")
    local vocab = positive_integer(config.vocab_size, "DistilBERT vocab_size")
    local width = positive_integer(config.hidden_size, "DistilBERT dim")
    local layers_count = positive_integer(config.num_hidden_layers, "DistilBERT n_layers")
    local heads = positive_integer(config.num_attention_heads, "DistilBERT n_heads")
    local intermediate = positive_integer(config.intermediate_size, "DistilBERT hidden_dim")
    local max_positions = positive_integer(config.max_position_embeddings, "DistilBERT max_position_embeddings")
    local context = config.context == nil and max_positions
        or positive_integer(config.context, "DistilBERT context")
    assert(context <= max_positions, "DistilBERT context cannot exceed max_position_embeddings")
    assert(width % heads == 0, "DistilBERT dim must be divisible by n_heads")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "DistilBERT dtype must be float32, float64, or bfloat16")
    local activation_name = config.activation or "gelu"
    local act = activation_module(activation_name)
    local dropout = dropout_value(config.dropout, "DistilBERT dropout", 0.1)
    local attention_dropout = dropout_value(config.attention_dropout, "DistilBERT attention_dropout", 0.1)
    local qa_dropout = dropout_value(config.qa_dropout, "DistilBERT qa_dropout", 0.1)
    local seq_dropout = dropout_value(config.seq_classif_dropout, "DistilBERT seq_classif_dropout", 0.2)
    local sinusoidal = config.sinusoidal_pos_embds == true
    local seed = config.seed == nil and 1 or positive_integer(config.seed, "DistilBERT seed")
    local padding_index = config.pad_token_id == 0 and 0 or nil

    local model = Module(model_forward)
    local embeddings = Module(embeddings_forward)
    embeddings:register_module("word_embeddings", nn.Embedding(vocab, width,
        { seed = seed + 1, device = device, dtype = format, padding_index = padding_index }))
    local position_embeddings = nn.Embedding(max_positions, width,
        { seed = seed + 2, device = device, dtype = format })
    if sinusoidal then
        sm.no_grad(function()
            position_embeddings.weight:copy_(sinusoidal_values(max_positions, width, device, format))
        end)
    end
    embeddings:register_module("position_embeddings", position_embeddings)
    embeddings:register_module("norm", nn.LayerNorm(width, { epsilon = 1e-12, device = device, dtype = format }))
    embeddings:register_module("dropout", nn.Dropout(dropout, { seed = seed + 3 }))
    embeddings:register_buffer("position_ids",
        sm.arange(1, max_positions + 1, { device = device, dtype = "int32" }):reshape({ 1, max_positions }),
        { persistent = false })
    model:register_module("embeddings", embeddings)

    local layers = nn.ModuleList()
    for index = 1, layers_count do
        local layer = Module(layer_forward)
        local attention = Module(attention_forward)
        attention._heads, attention._depth = heads, width / heads
        attention._dropout_probability = attention_dropout
        attention:register_module("q_lin", nn.Linear(width, width,
            { seed = seed + 10 + index, device = device, dtype = format }))
        attention:register_module("k_lin", nn.Linear(width, width,
            { seed = seed + 20 + index, device = device, dtype = format }))
        attention:register_module("v_lin", nn.Linear(width, width,
            { seed = seed + 30 + index, device = device, dtype = format }))
        attention:register_module("out_lin", nn.Linear(width, width,
            { seed = seed + 40 + index, device = device, dtype = format }))
        attention:register_module("prob_dropout", nn.Dropout(attention_dropout, { seed = seed + 50 + index }))
        layer:register_module("attention", attention)
        layer:register_module("sa_layer_norm", nn.LayerNorm(width,
            { epsilon = 1e-12, device = device, dtype = format }))
        local ffn = Module(ffn_forward)
        ffn.activate = act
        ffn:register_module("lin1", nn.Linear(width, intermediate,
            { seed = seed + 60 + index, device = device, dtype = format }))
        ffn:register_module("lin2", nn.Linear(intermediate, width,
            { seed = seed + 70 + index, device = device, dtype = format }))
        ffn:register_module("dropout", nn.Dropout(dropout, { seed = seed + 80 + index }))
        layer:register_module("ffn", ffn)
        layer:register_module("output_layer_norm", nn.LayerNorm(width,
            { epsilon = 1e-12, device = device, dtype = format }))
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    model:register_module("transformer", Module(transformer_forward):register_module("layers", layers))
    model._config = {
        vocab_size = vocab, hidden_size = width, num_hidden_layers = layers_count,
        num_attention_heads = heads, intermediate_size = intermediate,
        max_position_embeddings = max_positions, context = context,
        sinusoidal_pos_embds = sinusoidal, dropout = dropout, attention_dropout = attention_dropout,
        qa_dropout = qa_dropout, seq_classif_dropout = seq_dropout, activation = activation_name,
        pad_token_id = config.pad_token_id, bos_token_id = config.bos_token_id,
        eos_token_id = config.eos_token_id, num_labels = config.num_labels,
        dtype = format, seed = seed, initializer_range = config.initializer_range,
        architectures = config.architectures,
    }
    rawset(model, "config", model._config)
    model.context = context
    rawset(model, "_layers", layers)
    return model
end

function distilbert.new_for_sequence_classification(config, device)
    assert(type(config) == "table", "DistilBERT config must be a table")
    local base = distilbert.new(config, device)
    local info = base.config
    local num_labels = positive_integer(config.num_labels or 2, "DistilBERT num_labels")
    info.num_labels = num_labels
    local format, seed, width = info.dtype, info.seed or 1, info.hidden_size
    local model = Module(function(self, ids, options)
        local sequence = self.distilbert(ids, options)
        local pooled = sequence:select(2, 1)
        local hidden = self.pre_classifier(pooled)
        hidden = self.activate(hidden)
        hidden = self.dropout(hidden)
        return self.classifier(hidden), pooled
    end)
    model.activate = nn.relu
    model:register_module("distilbert", base)
    model:register_module("pre_classifier", nn.Linear(width, width,
        { seed = seed + 90, device = device, dtype = format }))
    model:register_module("dropout", nn.Dropout(info.seq_classif_dropout, { seed = seed + 91 }))
    model:register_module("classifier", nn.Linear(width, num_labels,
        { seed = seed + 92, device = device, dtype = format }))
    rawset(model, "_sequence_classification", true)
    rawset(model, "config", info)
    model.context = base.context
    return model
end

local function base_hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a DistilBERT model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    local embeddings = model.embeddings
    put("embeddings.word_embeddings.weight", embeddings.word_embeddings.weight)
    put("embeddings.position_embeddings.weight", embeddings.position_embeddings.weight)
    put("embeddings.LayerNorm.weight", embeddings.norm.weight)
    put("embeddings.LayerNorm.bias", embeddings.norm.bias)
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "transformer.layer." .. (index - 1)
        put(prefix .. ".attention.q_lin.weight", layer.attention.q_lin.weight)
        put(prefix .. ".attention.q_lin.bias", layer.attention.q_lin.bias)
        put(prefix .. ".attention.k_lin.weight", layer.attention.k_lin.weight)
        put(prefix .. ".attention.k_lin.bias", layer.attention.k_lin.bias)
        put(prefix .. ".attention.v_lin.weight", layer.attention.v_lin.weight)
        put(prefix .. ".attention.v_lin.bias", layer.attention.v_lin.bias)
        put(prefix .. ".attention.out_lin.weight", layer.attention.out_lin.weight)
        put(prefix .. ".attention.out_lin.bias", layer.attention.out_lin.bias)
        put(prefix .. ".sa_layer_norm.weight", layer.sa_layer_norm.weight)
        put(prefix .. ".sa_layer_norm.bias", layer.sa_layer_norm.bias)
        put(prefix .. ".ffn.lin1.weight", layer.ffn.lin1.weight)
        put(prefix .. ".ffn.lin1.bias", layer.ffn.lin1.bias)
        put(prefix .. ".ffn.lin2.weight", layer.ffn.lin2.weight)
        put(prefix .. ".ffn.lin2.bias", layer.ffn.lin2.bias)
        put(prefix .. ".output_layer_norm.weight", layer.output_layer_norm.weight)
        put(prefix .. ".output_layer_norm.bias", layer.output_layer_norm.bias)
    end
    return tensors
end

function distilbert.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a DistilBERT model")
    if model._sequence_classification then
        local tensors = {}
        for key, value in pairs(base_hf_tensors(model.distilbert)) do
            tensors["distilbert." .. key] = value
        end
        tensors["pre_classifier.weight"] = model.pre_classifier.weight:detach()
        tensors["pre_classifier.bias"] = model.pre_classifier.bias:detach()
        tensors["classifier.weight"] = model.classifier.weight:detach()
        tensors["classifier.bias"] = model.classifier.bias:detach()
        return tensors
    end
    return base_hf_tensors(model)
end

local function load_base(model, tensors)
    local config = assert(rawget(model, "config"), "expected a DistilBERT model")
    assert(type(tensors) == "table", "DistilBERT weights must be a tensor table")
    local used = {}
    local function take(key)
        local value = assert(tensors[key], "missing HF DistilBERT tensor: " .. key)
        used[key] = true
        return value
    end
    copy_parameter(model.embeddings.word_embeddings.weight,
        take("embeddings.word_embeddings.weight"), "embeddings.word_embeddings.weight")
    copy_parameter(model.embeddings.position_embeddings.weight,
        take("embeddings.position_embeddings.weight"), "embeddings.position_embeddings.weight")
    copy_parameter(model.embeddings.norm.weight,
        take("embeddings.LayerNorm.weight"), "embeddings.LayerNorm.weight")
    copy_parameter(model.embeddings.norm.bias,
        take("embeddings.LayerNorm.bias"), "embeddings.LayerNorm.bias")
    for index = 1, config.num_hidden_layers do
        local layer = model._layers[index]
        local prefix = "transformer.layer." .. (index - 1)
        for _, name in ipairs({ "attention.q_lin.weight", "attention.q_lin.bias",
            "attention.k_lin.weight", "attention.k_lin.bias",
            "attention.v_lin.weight", "attention.v_lin.bias",
            "attention.out_lin.weight", "attention.out_lin.bias",
            "sa_layer_norm.weight", "sa_layer_norm.bias",
            "ffn.lin1.weight", "ffn.lin1.bias", "ffn.lin2.weight", "ffn.lin2.bias",
            "output_layer_norm.weight", "output_layer_norm.bias" }) do
            local head, tail = name:match("^([^.]+)%.(.+)$")
            local target = layer[head]
            for segment in tail:gmatch("[^.]+") do target = target[segment] end
            copy_parameter(target, take(prefix .. "." .. name), prefix .. "." .. name)
        end
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF DistilBERT tensor: " .. tostring(key))
    end
    return model
end

function distilbert.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a DistilBERT model")
    if path_or_tensors == nil then path_or_tensors = {} end
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "DistilBERT weights must be a tensor table or Safetensors path")
    if model._sequence_classification then
        local base_tensors, head_tensors = {}, {}
        for key, value in pairs(tensors) do
            if key:sub(1, 11) == "distilbert." then
                local name = key:sub(12)
                assert(base_tensors[name] == nil, "duplicate DistilBERT checkpoint tensor: " .. name)
                base_tensors[name] = value
            elseif key == "pre_classifier.weight" or key == "pre_classifier.bias"
                or key == "classifier.weight" or key == "classifier.bias" then
                assert(head_tensors[key] == nil, "duplicate DistilBERT checkpoint tensor: " .. key)
                head_tensors[key] = value
            else
                error("unexpected HF DistilBERT tensor: " .. tostring(key), 0)
            end
        end
        load_base(model.distilbert, base_tensors)
        for _, name in ipairs({ "pre_classifier.weight", "pre_classifier.bias",
            "classifier.weight", "classifier.bias" }) do
            local head, tail = name:match("^([^.]+)%.(.+)$")
            copy_parameter(model[head][tail], assert(head_tensors[name],
                "missing HF DistilBERT tensor: " .. name), name)
        end
        return model
    end
    return load_base(model, tensors)
end

function distilbert.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "DistilBERT directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "DistilBERT save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown DistilBERT save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a DistilBERT model")
    local tensors = distilbert.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "DistilBERT save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "DistilBERT weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "DistilBERT output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local copy = {}
    for key, value in pairs(config) do copy[key] = value end
    if model._sequence_classification then
        copy.architectures = { "DistilBertForSequenceClassification" }
        copy.num_labels = config.num_labels
    else
        copy.architectures = { "DistilBertModel" }
    end
    copy.model_type = "distilbert"
    copy.vocab_size = config.vocab_size
    copy.max_position_embeddings = config.max_position_embeddings
    copy.sinusoidal_pos_embds = config.sinusoidal_pos_embds
    copy.n_layers = config.num_hidden_layers
    copy.n_heads = config.num_attention_heads
    copy.dim = config.hidden_size
    copy.hidden_dim = config.intermediate_size
    copy.dropout = config.dropout
    copy.attention_dropout = config.attention_dropout
    copy.activation = config.activation
    copy.initializer_range = config.initializer_range
    copy.qa_dropout = config.qa_dropout
    copy.seq_classif_dropout = config.seq_classif_dropout
    copy.pad_token_id = config.pad_token_id
    copy.bos_token_id = config.bos_token_id
    copy.eos_token_id = config.eos_token_id
    copy.torch_dtype = config.dtype
    copy.dtype = nil
    copy.seed = config.seed
    copy.context = config.context
    local content = json.encode(copy) .. "\n"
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
    assert(type(options) == "table", "DistilBERT from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype"
            or key == "sequence_classification",
            "unknown DistilBERT from_pretrained option: " .. tostring(key))
    end
    local config = distilbert.config_from_hf(json.decode(read_file(directory .. "/config.json")))
    if options.context ~= nil then
        assert(positive_integer(options.context, "DistilBERT context") <= config.max_position_embeddings,
            "DistilBERT context cannot exceed max_position_embeddings")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "DistilBERT dtype must be float32, float64, or bfloat16")
        config.dtype = options.dtype
    end
    local weights = options.weights
    if weights == nil then
        for _, candidate in ipairs({ "model.safetensors", "model.safetensors.index.json",
            "engine.safetensors", "engine.safetensors.index.json" }) do
            local file = io.open(directory .. "/" .. candidate, "rb")
            if file ~= nil then file:close() weights = candidate break end
        end
        assert(weights ~= nil, "DistilBERT weights not found in " .. directory)
    end
    local is_classifier = options.sequence_classification == true
    if config.architectures ~= nil then
        for _, name in ipairs(config.architectures) do
            if name == "DistilBertForSequenceClassification" then is_classifier = true end
        end
    end
    local model = is_classifier and distilbert.new_for_sequence_classification(config, options.device)
        or distilbert.new(config, options.device)
    return distilbert.load_hf_weights(model, directory .. "/" .. weights)
end

function distilbert.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "DistilBERT directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return distilbert
