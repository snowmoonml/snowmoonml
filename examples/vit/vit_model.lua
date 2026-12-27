-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal Vision Transformer adapter with HuggingFace config/state-dict
-- mapping. Architecture reference: transformers 4.30.2 modeling_vit.py /
-- configuration_vit.py. Pixel values use HuggingFace NCHW layout; patch
-- projection transposes them to Snowmoon channels-last Conv2d layout.

local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local model_directory = require("snowmoon.core.model_directory")
local nn = sm.nn
local Module = nn.Module
local parameter = require("snowmoon.nn.parameter")
local tensor = require("snowmoon.core.tensor")

local vit = {}

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function positive_number(value, label)
    assert(type(value) == "number" and value > 0 and value < math.huge,
        label .. " must be positive and finite")
    return value
end

local function pair(value, label)
    if type(value) == "number" then value = { value, value } end
    assert(type(value) == "table" and #value == 2,
        label .. " must be a positive integer or a pair of positive integers")
    return { positive_integer(value[1], label), positive_integer(value[2], label) }
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read ViT file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function activation_module(name)
    if name == "gelu" then return nn.GELU("none") end
    if name == "gelu_new" or name == "gelu_pytorch_tanh" then return nn.GELU("tanh") end
    if name == "relu" then return nn.ReLU() end
    if name == "silu" then return nn.SiLU() end
    if name == "quick_gelu" then
        return Module(function(self, value) return value * (value * 1.702):sigmoid() end)
    end
    error("unsupported ViT hidden_act: " .. tostring(name), 2)
end

local function copy_parameter(target, source, label)
    assert(source ~= nil, "missing HF ViT tensor: " .. label)
    local target_state, source_state = assert(tensor.state(target)), assert(tensor.state(source))
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "ViT checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "ViT checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "ViT checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local value = source_state.buffer.device == target_state.buffer.device
            and source or source:to(target_state.buffer.device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function vit.config_from_hf(config)
    assert(type(config) == "table", "HF ViT config must be a table")
    assert(config.model_type == nil or config.model_type == "vit", "expected a vit HuggingFace config")
    local width = positive_integer(config.hidden_size, "ViT hidden_size")
    local heads = positive_integer(config.num_attention_heads, "ViT num_attention_heads")
    assert(width % heads == 0, "ViT hidden_size must be divisible by num_attention_heads")
    local depth = positive_integer(config.num_hidden_layers, "ViT num_hidden_layers")
    local intermediate = positive_integer(config.intermediate_size, "ViT intermediate_size")
    local hidden_act = config.hidden_act == nil and "gelu" or config.hidden_act
    assert(hidden_act == "gelu" or hidden_act == "gelu_new" or hidden_act == "gelu_pytorch_tanh"
        or hidden_act == "relu" or hidden_act == "silu" or hidden_act == "quick_gelu",
        "ViT hidden_act must be gelu, gelu_new, relu, silu, or quick_gelu")
    local image_size = pair(config.image_size == nil and 224 or config.image_size, "ViT image_size")
    local patch_size = pair(config.patch_size == nil and 16 or config.patch_size, "ViT patch_size")
    for axis = 1, 2 do
        assert(image_size[axis] % patch_size[axis] == 0,
            "ViT image_size must be divisible by patch_size")
    end
    local channels = positive_integer(config.num_channels == nil and 3 or config.num_channels,
        "ViT num_channels")
    local qkv_bias = config.qkv_bias
    if qkv_bias == nil then qkv_bias = true end
    assert(type(qkv_bias) == "boolean", "ViT qkv_bias must be a boolean")
    local hidden_dropout = config.hidden_dropout_prob == nil and 0 or config.hidden_dropout_prob
    local attention_dropout = config.attention_probs_dropout_prob == nil and 0
        or config.attention_probs_dropout_prob
    assert(type(hidden_dropout) == "number" and hidden_dropout >= 0 and hidden_dropout < 1,
        "ViT hidden_dropout_prob must be in [0, 1)")
    assert(type(attention_dropout) == "number" and attention_dropout >= 0 and attention_dropout < 1,
        "ViT attention_probs_dropout_prob must be in [0, 1)")
    local epsilon = config.layer_norm_eps == nil and 1e-12 or config.layer_norm_eps
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "ViT layer_norm_eps must be positive and finite")
    local initializer = config.initializer_range == nil and 0.02 or config.initializer_range
    assert(type(initializer) == "number" and initializer > 0 and initializer < math.huge,
        "ViT initializer_range must be positive and finite")
    local num_labels = positive_integer(config.num_labels == nil and 2 or config.num_labels,
        "ViT num_labels")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil or format == "float16" then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "ViT dtype must be float32, float64, or bfloat16")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "ViT architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "ViT architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    return {
        model_type = "vit", hidden_size = width, num_attention_heads = heads,
        num_hidden_layers = depth, intermediate_size = intermediate, hidden_act = hidden_act,
        image_size = image_size, patch_size = patch_size, num_channels = channels,
        qkv_bias = qkv_bias, hidden_dropout_prob = hidden_dropout,
        attention_probs_dropout_prob = attention_dropout, layer_norm_eps = epsilon,
        initializer_range = initializer, num_labels = num_labels, dtype = format,
        seed = config.seed, architectures = architectures,
    }
end

local function make_layer(config, index, seed, device)
    local width, intermediate = config.hidden_size, config.intermediate_size
    local format, heads = config.dtype, config.num_attention_heads
    local head_dim = width / heads
    local attention_dropout = config.attention_probs_dropout_prob
    local hidden_dropout = config.hidden_dropout_prob
    local function attention_forward(self, hidden)
        local shape = hidden:shape()
        local batch, time = shape[1], shape[2]
        local query = self.query(hidden):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
        local key = self.key(hidden):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
        local value = self.value(hidden):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
        local scores = query:matmul(key:transpose(3, 4)) * (1 / math.sqrt(head_dim))
        local weights = scores:softmax(4)
        if self._attention_dropout_probability > 0 then weights = self.attention_dropout(weights) end
        local context = weights:matmul(value)
        context = context:transpose(2, 3):contiguous():reshape({ batch, time, width })
        local output = self.dense(context)
        if self._hidden_dropout_probability > 0 then output = self.hidden_dropout(output) end
        return output
    end
    local function mlp_forward(self, hidden)
        local output = self.output_dense(self.act(self.intermediate_dense(hidden)))
        if self._hidden_dropout_probability > 0 then output = self.mlp_dropout(output) end
        return output
    end
    local function layer_forward(self, hidden)
        local normed = self.layernorm_before(hidden)
        local attention_output = self.attention(normed)
        hidden = attention_output + hidden
        local post = self.layernorm_after(hidden)
        local feed = self.mlp(post)
        return feed + hidden
    end
    local attention = Module(attention_forward)
    attention:register_module("query", nn.Linear(width, width, {
        seed = seed + 1, device = device, bias = config.qkv_bias, dtype = format,
    }))
    attention:register_module("key", nn.Linear(width, width, {
        seed = seed + 2, device = device, bias = config.qkv_bias, dtype = format,
    }))
    attention:register_module("value", nn.Linear(width, width, {
        seed = seed + 3, device = device, bias = config.qkv_bias, dtype = format,
    }))
    attention:register_module("dense", nn.Linear(width, width, {
        seed = seed + 4, device = device, dtype = format,
    }))
    attention._attention_dropout_probability = attention_dropout
    attention._hidden_dropout_probability = hidden_dropout
    if attention_dropout > 0 then
        attention:register_module("attention_dropout", nn.Dropout(attention_dropout, { seed = seed + 5 }))
    end
    if hidden_dropout > 0 then
        attention:register_module("hidden_dropout", nn.Dropout(hidden_dropout, { seed = seed + 6 }))
    end
    local mlp = Module(mlp_forward)
    mlp:register_module("intermediate_dense", nn.Linear(width, intermediate, {
        seed = seed + 7, device = device, dtype = format,
    }))
    mlp:register_module("output_dense", nn.Linear(intermediate, width, {
        seed = seed + 8, device = device, dtype = format,
    }))
    mlp:register_module("act", activation_module(config.hidden_act))
    mlp._hidden_dropout_probability = hidden_dropout
    if hidden_dropout > 0 then
        mlp:register_module("mlp_dropout", nn.Dropout(hidden_dropout, { seed = seed + 9 }))
    end
    local layer = Module(layer_forward)
    layer:register_module("layernorm_before", nn.LayerNorm(width, {
        epsilon = config.layer_norm_eps, device = device, dtype = format,
    }))
    layer:register_module("layernorm_after", nn.LayerNorm(width, {
        epsilon = config.layer_norm_eps, device = device, dtype = format,
    }))
    layer:register_module("attention", attention)
    layer:register_module("mlp", mlp)
    layer._hidden_dropout_probability = hidden_dropout
    layer._attention_dropout_probability = attention_dropout
    return layer
end

local function make_base(config, device, pooling)
    local width = config.hidden_size
    local format = config.dtype
    local seed = config.seed == nil and 100 or config.seed
    local image_h, image_w = config.image_size[1], config.image_size[2]
    local patch_h, patch_w = config.patch_size[1], config.patch_size[2]
    local num_patches = (image_h / patch_h) * (image_w / patch_w)
    local projection = nn.Conv2d(config.num_channels, width, { patch_h, patch_w }, {
        stride = { patch_h, patch_w }, bias = true, seed = seed + 1, device = device, dtype = format,
    })
    local cls_values = {}
    local cls_random = require("snowmoon.core.random")(seed + 2)
    for index = 1, width do cls_values[index] = (cls_random() * 2 - 1) * 0.02 end
    local cls_token = parameter(cls_values, { 1, 1, width }, device, format)
    local position_values = {}
    local random = require("snowmoon.core.random")(seed + 3)
    for index = 1, (num_patches + 1) * width do
        position_values[index] = (random() * 2 - 1) * 0.02
    end
    local position = parameter(position_values, { 1, num_patches + 1, width }, device, format)
    local layers = nn.ModuleList()
    for index = 1, config.num_hidden_layers do
        local layer = make_layer(config, index, seed + index * 20, device)
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local sequence_norm = nn.LayerNorm(width, {
        epsilon = config.layer_norm_eps, device = device, dtype = format,
    })
    local function base_forward(self, pixel_values)
        local state = assert(tensor.state(pixel_values), "ViT pixel_values must be a tensor")
        local shape = state.shape
        assert(#shape == 4 and shape[1] > 0, "ViT pixel_values must have shape [batch, channels, height, width]")
        assert(shape[2] == config.num_channels,
            "ViT pixel_values must have " .. config.num_channels .. " channels")
        assert(shape[3] == image_h and shape[4] == image_w,
            "ViT pixel_values height and width must match image_size")
        assert(state.buffer.device == self.embeddings.patch_embeddings.weight:device(),
            "ViT pixel_values must be on the model device")
        local values = pixel_values
        if values:dtype() ~= format then values = values:cast(format) end
        local batch = values:shape()[1]
        local channels_last = values:permute({ 1, 3, 4, 2 }):contiguous()
        local patches = self.embeddings.patch_embeddings(channels_last)
        patches = patches:reshape({ batch, num_patches, width })
        local cls = self.embeddings.cls_token:expand({ batch, 1, width })
        local tokens = sm.concat({ cls, patches }, 2)
        tokens = tokens + self.embeddings.position_embeddings
        if self._hidden_dropout_probability > 0 then tokens = self.embeddings.dropout(tokens) end
        for index = 1, config.num_hidden_layers do
            tokens = self.layers[index](tokens)
        end
        return self.layernorm(tokens)
    end
    local embeddings = Module(function(self, values)
        return self.patch_embeddings(values)
    end)
    embeddings:register_module("patch_embeddings", projection)
    embeddings:register_parameter("cls_token", cls_token)
    embeddings:register_parameter("position_embeddings", position)
    embeddings._hidden_dropout_probability = config.hidden_dropout_prob
    if config.hidden_dropout_prob > 0 then
        embeddings:register_module("dropout", nn.Dropout(config.hidden_dropout_prob, { seed = seed + 4 }))
    end
    local base = Module(base_forward)
    base:register_module("embeddings", embeddings)
    base:register_module("layers", layers)
    base:register_module("layernorm", sequence_norm)
    base._hidden_dropout_probability = config.hidden_dropout_prob
    base._num_patches = num_patches
    base._config = config
    if pooling then
        local pooler = Module(function(self, tokens)
            local first = tokens:slice(2, 1, 1):reshape({ tokens:shape()[1], width })
            return self.dense(first):tanh()
        end)
        pooler:register_module("dense", nn.Linear(width, width, {
            seed = seed + 90, device = device, dtype = format,
        }))
        base:register_module("pooler", pooler)
    end
    return base
end

local function make_classifier(config, device)
    local base = make_base(config, device, false)
    local width, format = config.hidden_size, config.dtype
    local seed = config.seed == nil and 100 or config.seed
    local classifier = nn.Linear(width, config.num_labels, {
        seed = seed + 91, device = device, dtype = format,
    })
    local model = Module(function(self, pixel_values)
        local sequence = self.vit(pixel_values)
        local cls = sequence:slice(2, 1, 1):reshape({ sequence:shape()[1], width })
        return self.classifier(cls)
    end)
    model:register_module("vit", base)
    model:register_module("classifier", classifier)
    return model
end

function vit.new(config, device)
    assert(type(config) == "table", "ViT config must be a table")
    local normalized = vit.config_from_hf(config)
    local base = make_base(normalized, device, true)
    base.config = normalized
    return base
end

function vit.new_for_image_classification(config, device)
    assert(type(config) == "table", "ViT config must be a table")
    local normalized = vit.config_from_hf(config)
    local model = make_classifier(normalized, device)
    model.config = normalized
    return model
end

local function is_classifier(model)
    return model.classifier ~= nil
end

local function tensor_entries(model)
    local config = model.config
    local prefix = is_classifier(model) and "vit." or ""
    local base = is_classifier(model) and model.vit or model
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put(prefix .. "embeddings.cls_token", base.embeddings.cls_token)
    put(prefix .. "embeddings.position_embeddings", base.embeddings.position_embeddings)
    put(prefix .. "embeddings.patch_embeddings.projection.weight",
        base.embeddings.patch_embeddings.weight:permute({ 1, 4, 2, 3 }):contiguous())
    put(prefix .. "embeddings.patch_embeddings.projection.bias",
        base.embeddings.patch_embeddings.bias)
    for index = 1, config.num_hidden_layers do
        local layer = base.layers[index]
        local p = prefix .. "encoder.layer." .. (index - 1) .. "."
        for _, name in ipairs({ "query", "key", "value" }) do
            put(p .. "attention.attention." .. name .. ".weight", layer.attention[name].weight)
            if config.qkv_bias then put(p .. "attention.attention." .. name .. ".bias", layer.attention[name].bias) end
        end
        put(p .. "attention.output.dense.weight", layer.attention.dense.weight)
        put(p .. "attention.output.dense.bias", layer.attention.dense.bias)
        put(p .. "intermediate.dense.weight", layer.mlp.intermediate_dense.weight)
        put(p .. "intermediate.dense.bias", layer.mlp.intermediate_dense.bias)
        put(p .. "output.dense.weight", layer.mlp.output_dense.weight)
        put(p .. "output.dense.bias", layer.mlp.output_dense.bias)
        put(p .. "layernorm_before.weight", layer.layernorm_before.weight)
        put(p .. "layernorm_before.bias", layer.layernorm_before.bias)
        put(p .. "layernorm_after.weight", layer.layernorm_after.weight)
        put(p .. "layernorm_after.bias", layer.layernorm_after.bias)
    end
    put(prefix .. "layernorm.weight", base.layernorm.weight)
    put(prefix .. "layernorm.bias", base.layernorm.bias)
    if base.pooler ~= nil then
        put(prefix .. "pooler.dense.weight", base.pooler.dense.weight)
        put(prefix .. "pooler.dense.bias", base.pooler.dense.bias)
    end
    if is_classifier(model) then
        put("classifier.weight", model.classifier.weight)
        put("classifier.bias", model.classifier.bias)
    end
    return tensors
end

function vit.hf_tensors(model)
    assert(type(model) == "table" and model.config ~= nil, "expected a ViT model")
    return tensor_entries(model)
end

function vit.load_hf_weights(model, path_or_tensors)
    assert(type(model) == "table" and model.config ~= nil, "expected a ViT model")
    local config = model.config
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors, { float16 = "float32" })
    end
    assert(type(tensors) == "table", "ViT weights must be a tensor table or Safetensors path")
    local classifier = is_classifier(model)
    local prefix = classifier and "vit." or ""
    local base = classifier and model.vit or model
    local used = {}
    local function take(key, optional)
        if tensors[key] == nil then
            assert(optional, "missing HF ViT tensor: " .. key)
            return nil
        end
        used[key] = true
        return tensors[key]
    end
    copy_parameter(base.embeddings.cls_token, take(prefix .. "embeddings.cls_token"),
        prefix .. "embeddings.cls_token")
    local projection_weight = take(prefix .. "embeddings.patch_embeddings.projection.weight")
    assert(projection_weight ~= nil, "missing HF ViT tensor: " .. prefix
        .. "embeddings.patch_embeddings.projection.weight")
    local expected_conv = { config.hidden_size, config.num_channels, config.patch_size[1], config.patch_size[2] }
    local weight_state = assert(tensor.state(projection_weight), "ViT projection weight must be a tensor")
    assert(#weight_state.shape == 4, "ViT checkpoint shape mismatch: patch projection weight")
    for axis = 1, 4 do
        assert(weight_state.shape[axis] == expected_conv[axis],
            "ViT checkpoint shape mismatch: patch projection weight")
    end
    copy_parameter(base.embeddings.patch_embeddings.weight,
        projection_weight:permute({ 1, 3, 4, 2 }):contiguous(),
        prefix .. "embeddings.patch_embeddings.projection.weight")
    copy_parameter(base.embeddings.patch_embeddings.bias,
        take(prefix .. "embeddings.patch_embeddings.projection.bias"),
        prefix .. "embeddings.patch_embeddings.projection.bias")
    copy_parameter(base.embeddings.position_embeddings,
        take(prefix .. "embeddings.position_embeddings"), prefix .. "embeddings.position_embeddings")
    for index = 1, config.num_hidden_layers do
        local layer = base.layers[index]
        local p = prefix .. "encoder.layer." .. (index - 1) .. "."
        for _, name in ipairs({ "query", "key", "value" }) do
            local weight_key = p .. "attention.attention." .. name .. ".weight"
            copy_parameter(layer.attention[name].weight, take(weight_key), weight_key)
            if config.qkv_bias then
                local bias_key = p .. "attention.attention." .. name .. ".bias"
                copy_parameter(layer.attention[name].bias, take(bias_key), bias_key)
            end
        end
        local attention_weight = p .. "attention.output.dense.weight"
        local attention_bias = p .. "attention.output.dense.bias"
        copy_parameter(layer.attention.dense.weight, take(attention_weight), attention_weight)
        copy_parameter(layer.attention.dense.bias, take(attention_bias), attention_bias)
        local intermediate_weight = p .. "intermediate.dense.weight"
        local intermediate_bias = p .. "intermediate.dense.bias"
        copy_parameter(layer.mlp.intermediate_dense.weight, take(intermediate_weight), intermediate_weight)
        copy_parameter(layer.mlp.intermediate_dense.bias, take(intermediate_bias), intermediate_bias)
        local output_weight = p .. "output.dense.weight"
        local output_bias = p .. "output.dense.bias"
        copy_parameter(layer.mlp.output_dense.weight, take(output_weight), output_weight)
        copy_parameter(layer.mlp.output_dense.bias, take(output_bias), output_bias)
        for _, name in ipairs({ "layernorm_before", "layernorm_after" }) do
            local weight_key = p .. name .. ".weight"
            local bias_key = p .. name .. ".bias"
            copy_parameter(layer[name].weight, take(weight_key), weight_key)
            copy_parameter(layer[name].bias, take(bias_key), bias_key)
        end
    end
    local norm_weight = prefix .. "layernorm.weight"
    local norm_bias = prefix .. "layernorm.bias"
    copy_parameter(base.layernorm.weight, take(norm_weight), norm_weight)
    copy_parameter(base.layernorm.bias, take(norm_bias), norm_bias)
    if base.pooler ~= nil then
        local pooler_weight = prefix .. "pooler.dense.weight"
        local pooler_bias = prefix .. "pooler.dense.bias"
        copy_parameter(base.pooler.dense.weight, take(pooler_weight), pooler_weight)
        copy_parameter(base.pooler.dense.bias, take(pooler_bias), pooler_bias)
    end
    if classifier then
        local classifier_weight = take("classifier.weight")
        local classifier_bias = take("classifier.bias")
        copy_parameter(model.classifier.weight, classifier_weight, "classifier.weight")
        copy_parameter(model.classifier.bias, classifier_bias, "classifier.bias")
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF ViT tensor: " .. tostring(key))
    end
    return model
end

function vit.save_pretrained(model, directory, options)
    assert(type(model) == "table" and model.config ~= nil, "expected a ViT model")
    assert(type(directory) == "string" and directory ~= "", "ViT directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "ViT save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown ViT save_pretrained option: " .. tostring(key))
    end
    local config = model.config
    local tensors = vit.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "ViT save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "ViT weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "ViT output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local architectures = { is_classifier(model) and "ViTForImageClassification" or "ViTModel" }
    local data = {
        model_type = "vit", architectures = architectures, hidden_size = config.hidden_size,
        num_attention_heads = config.num_attention_heads, num_hidden_layers = config.num_hidden_layers,
        intermediate_size = config.intermediate_size, hidden_act = config.hidden_act,
        image_size = config.image_size, patch_size = config.patch_size, num_channels = config.num_channels,
        qkv_bias = config.qkv_bias, hidden_dropout_prob = config.hidden_dropout_prob,
        attention_probs_dropout_prob = config.attention_probs_dropout_prob,
        layer_norm_eps = config.layer_norm_eps, initializer_range = config.initializer_range,
        num_labels = config.num_labels, torch_dtype = config.dtype, seed = config.seed,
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
    assert(type(options) == "table", "ViT from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "seed" or key == "weights" or key == "dtype"
            or key == "image_classification",
            "unknown ViT from_pretrained option: " .. tostring(key))
    end
    local raw_config = json.decode(read_file(directory .. "/config.json"))
    local config = vit.config_from_hf(raw_config)
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "ViT dtype must be float32, float64, or bfloat16")
        config.dtype = options.dtype
    end
    local classifier = options.image_classification
    assert(classifier == nil or type(classifier) == "boolean",
        "ViT image_classification must be a boolean")
    if classifier == nil and config.architectures ~= nil then
        for _, name in ipairs(config.architectures) do
            if name == "ViTForImageClassification" then classifier = true break end
        end
    end
    classifier = classifier == true
    local weights = options.weights
    if weights == nil then
        for _, candidate in ipairs({ "model.safetensors", "model.safetensors.index.json",
            "engine.safetensors", "engine.safetensors.index.json" }) do
            local path = directory .. "/" .. candidate
            local file = io.open(path, "rb")
            if file ~= nil then file:close() weights = candidate break end
        end
        assert(weights ~= nil, "ViT weights not found in " .. directory)
    end
    local model = classifier and vit.new_for_image_classification(config, options.device)
        or vit.new(config, options.device)
    return vit.load_hf_weights(model, directory .. "/" .. weights)
end

function vit.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "ViT directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return vit
