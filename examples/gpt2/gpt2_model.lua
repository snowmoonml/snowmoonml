-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal GPT-2 decoder with HuggingFace GPT-2 config/Conv1D state-dict mapping.
-- Architecture reference: transformers 4.30.2 modeling_gpt2.py / configuration_gpt2.py.

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local binding = require("snowmoon.nn.parameter_binding")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local dtype = require("snowmoon.core.dtype")
local json = require("snowmoon.core.json")
local nn = sm.nn
local Module = nn.Module
local tensor = require("snowmoon.core.tensor")

local gpt2 = {}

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
    assert(type(value) == "number" and value >= 0 and value <= 1 and value == value,
        label .. " must be finite in [0, 1]")
    return value
end

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read GPT-2 file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function attention_forward(self, hidden, cache, mask)
    local shape = hidden:shape()
    local batch, time = shape[1], shape[2]
    assert(#shape == 3 and batch > 0 and time > 0 and shape[3] == self.width,
        "GPT-2 attention expects [batch, time, width]")
    local divisor = math.sqrt(self.depth)
    local scale = 1
    if self.scale_attn_weights then scale = scale / divisor end
    if self.scale_attn_by_inverse_layer_idx then scale = scale / (self.layer_index + 1) end
    local options = { causal = true }
    if scale ~= 1 / divisor then options.scale = scale end
    if cache ~= nil then options.cache = cache end
    if mask ~= nil then options.attention_mask = mask end
    local function heads(value)
        return value:reshape({ batch, time, self.heads, self.depth }):transpose(2, 3)
    end
    local query = heads(self.q_proj(hidden))
    local key = heads(self.k_proj(hidden))
    local value = heads(self.v_proj(hidden))
    local attended = nn.scaled_dot_product_attention(query, key, value, options)
    if attended:dtype() ~= hidden:dtype() then attended = attended:cast(hidden:dtype()) end
    attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, self.width })
    return self.out_proj(attended)
end

local function apply_activation(self, value)
    local name = self.activation_function
    if name == "gelu_new" then return nn.gelu(value) end
    if name == "gelu" then return nn.gelu(value, "none") end
    if name == "relu" then return nn.relu(value) end
    if name == "silu" then return nn.silu(value) end
    return nn.tanh(value)
end

local function block_forward(self, hidden, cache, mask)
    if tensor.state(hidden) and hidden:dtype() == "bfloat16" then
        return block_forward(self, hidden:cast("float32"), cache, mask):cast("bfloat16")
    end
    hidden = hidden + self.attn(self.ln_1(hidden), cache, mask)
    return hidden + self.c_proj(apply_activation(self, self.c_fc(self.ln_2(hidden))))
end

local function forward(self, input, options)
    local shape = input:shape()
    local batch, time = shape[1], shape[2]
    assert(#shape == 2 and batch > 0 and time > 0,
        "GPT-2 expects one-based token IDs shaped [batch, time]")
    local caches, padding_mask, position_ids
    if options ~= nil then
        assert(type(options) == "table", "GPT-2 forward options must be a table")
        for key in pairs(options) do
            assert(key == "caches" or key == "padding_mask" or key == "position_ids",
                "unknown GPT-2 forward option: " .. tostring(key))
        end
        caches, padding_mask, position_ids = options.caches, options.padding_mask, options.position_ids
        if caches ~= nil then
            assert(type(caches) == "table" and #caches == #self._blocks,
                "GPT-2 caches must provide one KVCache per layer")
            for index = 1, #caches do
                assert(caches[index] ~= nil and caches[index]:capacity() >= self.context,
                    "GPT-2 cache " .. index .. " capacity must cover the model context")
            end
        end
    end
    local offset = 0
    if caches then
        offset = caches[1]:length()
        for index = 2, #self._blocks do
            assert(caches[index]:length() == offset, "GPT-2 caches must have equal populated lengths")
        end
    end
    local total = offset + time
    assert(total <= self.context, "GPT-2 sequence exceeds the model context")
    if padding_mask ~= nil then
        local state = tensor.state(padding_mask)
        assert(state and state.buffer.device == input:device()
            and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"),
            "GPT-2 padding_mask must be an FP32 tensor on the input device (or FP64)")
        assert(#state.shape == 2 and state.shape[1] == batch and state.shape[2] == total,
            "GPT-2 padding_mask expects [batch, total_length]")
    end
    if position_ids ~= nil then
        local state = tensor.state(position_ids)
        assert(state and state.buffer.device == input:device()
            and (state.buffer.dtype == "int32" or state.buffer.dtype == "int64"),
            "GPT-2 position_ids must be an integer tensor on the input device")
        assert(#state.shape == 2 and state.shape[1] == batch and state.shape[2] == time,
            "GPT-2 position_ids expects [batch, time]")
    end
    local positions = position_ids or self.position_ids:slice(1, offset + 1, offset + time)
    local hidden
    if tensor.state(self.wte.weight).buffer.dtype == "bfloat16" then
        hidden = self.wte(input):cast("float32") + self.wpe(positions):cast("float32")
    else
        hidden = self.wte(input) + self.wpe(positions)
    end
    local padding_blocked
    if padding_mask ~= nil then
        local valid = padding_mask:eq(0):contiguous()
        local valid_current = valid:slice(2, offset + 1, total):contiguous()
        padding_blocked = (1 - valid_current):reshape({ batch, time, 1 })
            + (1 - valid):reshape({ batch, 1, total })
        local hidden_format = tensor.state(hidden).buffer.dtype
        if padding_blocked:dtype() ~= hidden_format then padding_blocked = padding_blocked:cast(hidden_format) end
    end
    for index = 1, #self._blocks do
        hidden = self._blocks[index](hidden, caches and caches[index] or nil, padding_blocked)
    end
    return self.lm_head(self.ln_f(hidden))
end

function gpt2.config_from_hf(config)
    assert(type(config) == "table", "HF GPT-2 config must be a table")
    assert(config.model_type == "gpt2", "expected a gpt2 HuggingFace config")
    local activation_function = config.activation_function or "gelu_new"
    if activation_function == "gelu_pytorch_tanh" then activation_function = "gelu_new" end
    assert(activation_function == "gelu_new" or activation_function == "gelu"
        or activation_function == "relu" or activation_function == "silu"
        or activation_function == "tanh",
        "expected gelu_new, gelu, gelu_pytorch_tanh, relu, silu, or tanh activation")
    local max_positions = config.n_positions or config.n_ctx or config.max_position_embeddings
    assert(max_positions ~= nil, "GPT-2 config requires n_positions/n_ctx/max_position_embeddings")
    max_positions = positive_integer(max_positions, "GPT-2 n_positions")
    local context = config.context == nil and max_positions or positive_integer(config.context, "GPT-2 context")
    assert(context <= max_positions, "GPT-2 context cannot exceed n_positions")
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-2 layer_norm_epsilon must be positive and finite")
    local intermediate = config.n_inner
    if intermediate == nil or intermediate == json.null then
        intermediate = config.intermediate_size
    end
    if intermediate ~= nil then
        intermediate = positive_integer(intermediate, "GPT-2 n_inner")
    end
    assert(config.tie_word_embeddings == nil or type(config.tie_word_embeddings) == "boolean",
        "GPT-2 tie_word_embeddings must be a boolean")
    assert(config.scale_attn_weights == nil or type(config.scale_attn_weights) == "boolean",
        "GPT-2 scale_attn_weights must be a boolean")
    assert(config.scale_attn_by_inverse_layer_idx == nil
        or type(config.scale_attn_by_inverse_layer_idx) == "boolean",
        "GPT-2 scale_attn_by_inverse_layer_idx must be a boolean")
    assert(config.reorder_and_upcast_attn == nil or type(config.reorder_and_upcast_attn) == "boolean",
        "GPT-2 reorder_and_upcast_attn must be a boolean")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "GPT-2 architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "GPT-2 architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "GPT-2 initializer_range must be positive and finite")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-2 dtype must be float32, float64, or bfloat16")
    local head_dim = positive_integer(config.n_embd, "GPT-2 n_embd") / positive_integer(config.n_head, "GPT-2 n_head")
    assert(head_dim == math.floor(head_dim) and head_dim >= 1, "GPT-2 n_embd must divide by n_head")
    return {
        vocab_size = positive_integer(config.vocab_size, "GPT-2 vocab_size"),
        hidden_size = positive_integer(config.n_embd, "GPT-2 n_embd"),
        num_heads = positive_integer(config.n_head, "GPT-2 n_head"),
        num_layers = positive_integer(config.n_layer, "GPT-2 n_layer"),
        max_positions = max_positions, context = context,
        layer_norm_epsilon = epsilon, tie_word_embeddings = config.tie_word_embeddings ~= false,
        activation_function = activation_function, intermediate_size = intermediate,
        dtype = format, seed = config.seed,
        scale_attn_weights = config.scale_attn_weights ~= false,
        scale_attn_by_inverse_layer_idx = config.scale_attn_by_inverse_layer_idx == true,
        reorder_and_upcast_attn = config.reorder_and_upcast_attn == true,
        resid_pdrop = dropout_value(config.resid_pdrop, "GPT-2 resid_pdrop", 0),
        embd_pdrop = dropout_value(config.embd_pdrop, "GPT-2 embd_pdrop", 0),
        attn_pdrop = dropout_value(config.attn_pdrop, "GPT-2 attn_pdrop", 0),
        bos_token_id = optional_token_id(config.bos_token_id, "GPT-2 bos_token_id"),
        eos_token_id = optional_token_id(config.eos_token_id, "GPT-2 eos_token_id"),
        pad_token_id = optional_token_id(config.pad_token_id, "GPT-2 pad_token_id"),
        architectures = architectures, initializer_range = initializer_range,
    }
end

function gpt2.new(config, device)
    assert(type(config) == "table", "GPT-2 config must be a table")
    local fields = { vocab_size = true, hidden_size = true, num_heads = true, num_layers = true,
        max_positions = true, context = true, layer_norm_epsilon = true, tie_word_embeddings = true,
        activation_function = true, intermediate_size = true, dtype = true, seed = true,
        scale_attn_weights = true, scale_attn_by_inverse_layer_idx = true,
        reorder_and_upcast_attn = true, resid_pdrop = true, embd_pdrop = true, attn_pdrop = true,
        bos_token_id = true, eos_token_id = true, pad_token_id = true,
        architectures = true, initializer_range = true }
    binding.options(config, fields, "GPT-2")
    local vocab_size = positive_integer(config.vocab_size, "GPT-2 vocab_size")
    local hidden_size = positive_integer(config.hidden_size, "GPT-2 hidden_size")
    local num_heads = positive_integer(config.num_heads, "GPT-2 num_heads")
    local num_layers = positive_integer(config.num_layers, "GPT-2 num_layers")
    local max_positions = positive_integer(config.max_positions, "GPT-2 max_positions")
    local context = config.context == nil and max_positions or positive_integer(config.context, "GPT-2 context")
    assert(context <= max_positions, "GPT-2 context cannot exceed max_positions")
    assert(hidden_size % num_heads == 0, "GPT-2 hidden_size must be divisible by num_heads")
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-2 layer_norm_epsilon must be positive and finite")
    local format = config.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-2 dtype must be float32, float64, or bfloat16")
    local activation_function = config.activation_function or "gelu_new"
    if activation_function == "gelu_pytorch_tanh" then activation_function = "gelu_new" end
    assert(activation_function == "gelu_new" or activation_function == "gelu" or activation_function == "relu"
        or activation_function == "silu" or activation_function == "tanh",
        "expected gelu_new, gelu, gelu_pytorch_tanh, relu, silu, or tanh activation")
    local intermediate_size = config.intermediate_size == nil and 4 * hidden_size
        or positive_integer(config.intermediate_size, "GPT-2 intermediate_size")
    local seed = config.seed == nil and 1 or positive_integer(config.seed, "GPT-2 seed")
    local tie_word_embeddings = config.tie_word_embeddings == true
    local scale_attn_weights = config.scale_attn_weights ~= false
    local scale_attn_by_inverse_layer_idx = config.scale_attn_by_inverse_layer_idx == true
    local resid_pdrop = dropout_value(config.resid_pdrop, "GPT-2 resid_pdrop", 0)
    local embd_pdrop = dropout_value(config.embd_pdrop, "GPT-2 embd_pdrop", 0)
    local attn_pdrop = dropout_value(config.attn_pdrop, "GPT-2 attn_pdrop", 0)
    local wte = nn.Embedding(vocab_size, hidden_size, { seed = seed + 1, device = device, dtype = format })
    local wpe = nn.Embedding(max_positions, hidden_size, { seed = seed + 2, device = device, dtype = format })
    local blocks = {}
    local model = Module(forward)
    model:register_module("wte", wte):register_module("wpe", wpe)
    local head_dim = hidden_size / num_heads
    for index = 1, num_layers do
        local offset = seed + index * 100
        local block = Module(block_forward)
        local attention = Module(attention_forward)
        attention:register_module("q_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 1, device = device, bias = true, dtype = format }))
        attention:register_module("k_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 2, device = device, bias = true, dtype = format }))
        attention:register_module("v_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 3, device = device, bias = true, dtype = format }))
        attention:register_module("out_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 4, device = device, bias = true, dtype = format }))
        attention.width, attention.heads, attention.depth = hidden_size, num_heads, head_dim
        rawset(attention, "layer_index", index)
        rawset(attention, "scale_attn_weights", scale_attn_weights)
        rawset(attention, "scale_attn_by_inverse_layer_idx", scale_attn_by_inverse_layer_idx)
        local ln_1 = nn.LayerNorm(hidden_size, { epsilon = epsilon, device = device, dtype = format })
        local ln_2 = nn.LayerNorm(hidden_size, { epsilon = epsilon, device = device, dtype = format })
        local c_fc = nn.Linear(hidden_size, intermediate_size, { seed = offset + 5, device = device, bias = true, dtype = format })
        local c_proj = nn.Linear(intermediate_size, hidden_size, { seed = offset + 6, device = device, bias = true, dtype = format })
        block:register_module("ln_1", ln_1):register_module("attn", attention)
            :register_module("ln_2", ln_2):register_module("c_fc", c_fc):register_module("c_proj", c_proj)
        rawset(block, "activation_function", activation_function)
        model:register_module("block" .. index, block)
        blocks[index] = block
    end
    local ln_f = nn.LayerNorm(hidden_size, { epsilon = epsilon, device = device, dtype = format })
    local head_options = { seed = seed + 3, device = device, bias = false, dtype = format }
    if tie_word_embeddings then head_options.weight = wte.weight end
    local lm_head = nn.Linear(hidden_size, vocab_size, head_options)
    model:register_module("ln_f", ln_f):register_module("lm_head", lm_head)
    local position_ids = sm.arange(1, context + 1, { device = device, dtype = "int32" })
    model:register_buffer("position_ids", position_ids, { persistent = false })
    rawset(model, "_blocks", blocks)
    rawset(model, "context", context)
    rawset(model, "config", {
        vocab_size = vocab_size, hidden_size = hidden_size, num_heads = num_heads, num_layers = num_layers,
        max_positions = max_positions, context = context, layer_norm_epsilon = epsilon,
        tie_word_embeddings = tie_word_embeddings, activation_function = activation_function,
        intermediate_size = intermediate_size, dtype = format,
        scale_attn_weights = scale_attn_weights,
        scale_attn_by_inverse_layer_idx = scale_attn_by_inverse_layer_idx,
        reorder_and_upcast_attn = config.reorder_and_upcast_attn == true,
        resid_pdrop = resid_pdrop, embd_pdrop = embd_pdrop, attn_pdrop = attn_pdrop,
        bos_token_id = config.bos_token_id, eos_token_id = config.eos_token_id,
        pad_token_id = config.pad_token_id, architectures = config.architectures,
        initializer_range = config.initializer_range,
    })
    return model
end

local function copy_parameter(target, source, label)
    assert(source ~= nil, "missing checkpoint tensor: " .. label)
    local target_state, source_state = tensor.state(target), tensor.state(source)
    assert(target_state and source_state, "GPT-2 checkpoint entry is not a tensor: " .. label)
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "GPT-2 checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    assert(#target_state.shape == #source_state.shape, "GPT-2 checkpoint shape mismatch: " .. label)
    for axis = 1, #target_state.shape do
        assert(target_state.shape[axis] == source_state.shape[axis],
            "GPT-2 checkpoint shape mismatch: " .. label)
    end
    sm.no_grad(function()
        local destination_device = target_state.buffer.device
        local value = source_state.buffer.device == destination_device and source or source:to(destination_device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

local function split_qkv_weight(source, width)
    local parts = {}
    for index = 1, 3 do
        parts[index] = source:slice(2, (index - 1) * width + 1, index * width):transpose(1, 2):contiguous()
    end
    return unpack(parts)
end

local function split_qkv_bias(source, width)
    local parts = {}
    for index = 1, 3 do
        parts[index] = source:slice(1, (index - 1) * width + 1, index * width):contiguous()
    end
    return unpack(parts)
end

function gpt2.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a GPT-2 model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "GPT-2 weights must be a tensor table or Safetensors path")
    local used = {}
    local function take(key)
        used[key] = true
        return assert(tensors[key], "missing HF GPT-2 tensor: " .. key)
    end
    copy_parameter(model.wte.weight, take("transformer.wte.weight"), "transformer.wte.weight")
    copy_parameter(model.wpe.weight, take("transformer.wpe.weight"), "transformer.wpe.weight")
    local width = config.hidden_size
    for index = 0, config.num_layers - 1 do
        local block = model._blocks[index + 1]
        local prefix = "transformer.h." .. index
        copy_parameter(block.ln_1.weight, take(prefix .. ".ln_1.weight"), prefix .. ".ln_1.weight")
        copy_parameter(block.ln_1.bias, take(prefix .. ".ln_1.bias"), prefix .. ".ln_1.bias")
        copy_parameter(block.ln_2.weight, take(prefix .. ".ln_2.weight"), prefix .. ".ln_2.weight")
        copy_parameter(block.ln_2.bias, take(prefix .. ".ln_2.bias"), prefix .. ".ln_2.bias")
        local q_weight, k_weight, v_weight = split_qkv_weight(
            take(prefix .. ".attn.c_attn.weight"), width)
        local q_bias, k_bias, v_bias = split_qkv_bias(
            take(prefix .. ".attn.c_attn.bias"), width)
        copy_parameter(block.attn.q_proj.weight, q_weight, prefix .. ".attn.c_attn.weight[q]")
        copy_parameter(block.attn.k_proj.weight, k_weight, prefix .. ".attn.c_attn.weight[k]")
        copy_parameter(block.attn.v_proj.weight, v_weight, prefix .. ".attn.c_attn.weight[v]")
        copy_parameter(block.attn.q_proj.bias, q_bias, prefix .. ".attn.c_attn.bias[q]")
        copy_parameter(block.attn.k_proj.bias, k_bias, prefix .. ".attn.c_attn.bias[k]")
        copy_parameter(block.attn.v_proj.bias, v_bias, prefix .. ".attn.c_attn.bias[v]")
        copy_parameter(block.attn.out_proj.weight,
            take(prefix .. ".attn.c_proj.weight"):transpose(1, 2):contiguous(),
            prefix .. ".attn.c_proj.weight")
        copy_parameter(block.attn.out_proj.bias, take(prefix .. ".attn.c_proj.bias"),
            prefix .. ".attn.c_proj.bias")
        copy_parameter(block.c_fc.weight,
            take(prefix .. ".mlp.c_fc.weight"):transpose(1, 2):contiguous(),
            prefix .. ".mlp.c_fc.weight")
        copy_parameter(block.c_fc.bias, take(prefix .. ".mlp.c_fc.bias"), prefix .. ".mlp.c_fc.bias")
        copy_parameter(block.c_proj.weight,
            take(prefix .. ".mlp.c_proj.weight"):transpose(1, 2):contiguous(),
            prefix .. ".mlp.c_proj.weight")
        copy_parameter(block.c_proj.bias, take(prefix .. ".mlp.c_proj.bias"), prefix .. ".mlp.c_proj.bias")
    end
    copy_parameter(model.ln_f.weight, take("transformer.ln_f.weight"), "transformer.ln_f.weight")
    copy_parameter(model.ln_f.bias, take("transformer.ln_f.bias"), "transformer.ln_f.bias")
    if tensors["lm_head.bias"] ~= nil then
        assert(false, "GPT-2 checkpoint lm_head must not have a bias")
    end
    if tensors["lm_head.weight"] ~= nil then
        copy_parameter(model.lm_head.weight, take("lm_head.weight"), "lm_head.weight")
    elseif not config.tie_word_embeddings then
        copy_parameter(model.lm_head.weight, take("transformer.wte.weight"),
            "transformer.wte.weight (tied lm_head)")
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF GPT-2 tensor: " .. tostring(key))
    end
    return model
end

function gpt2.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a GPT-2 model")
    local tensors = {}
    local function put(key, value) tensors[key] = value:detach() end
    put("transformer.wte.weight", model.wte.weight)
    put("transformer.wpe.weight", model.wpe.weight)
    for index = 0, config.num_layers - 1 do
        local block = model._blocks[index + 1]
        local prefix = "transformer.h." .. index
        put(prefix .. ".ln_1.weight", block.ln_1.weight)
        put(prefix .. ".ln_1.bias", block.ln_1.bias)
        put(prefix .. ".ln_2.weight", block.ln_2.weight)
        put(prefix .. ".ln_2.bias", block.ln_2.bias)
        put(prefix .. ".attn.c_attn.weight", sm.concat({
            block.attn.q_proj.weight:detach():transpose(1, 2),
            block.attn.k_proj.weight:detach():transpose(1, 2),
            block.attn.v_proj.weight:detach():transpose(1, 2),
        }, 2))
        put(prefix .. ".attn.c_attn.bias", sm.concat({
            block.attn.q_proj.bias:detach(),
            block.attn.k_proj.bias:detach(),
            block.attn.v_proj.bias:detach(),
        }, 1))
        put(prefix .. ".attn.c_proj.weight", block.attn.out_proj.weight:detach():transpose(1, 2))
        put(prefix .. ".attn.c_proj.bias", block.attn.out_proj.bias)
        put(prefix .. ".mlp.c_fc.weight", block.c_fc.weight:detach():transpose(1, 2))
        put(prefix .. ".mlp.c_fc.bias", block.c_fc.bias)
        put(prefix .. ".mlp.c_proj.weight", block.c_proj.weight:detach():transpose(1, 2))
        put(prefix .. ".mlp.c_proj.bias", block.c_proj.bias)
    end
    put("transformer.ln_f.weight", model.ln_f.weight)
    put("transformer.ln_f.bias", model.ln_f.bias)
    if not config.tie_word_embeddings then put("lm_head.weight", model.lm_head.weight) end
    return tensors
end

function gpt2.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-2 directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-2 save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown GPT-2 save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a GPT-2 model")
    local tensors = gpt2.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights
        or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "GPT-2 save_pretrained weights must be a nonempty path")
    local max_shard_size = options.max_shard_size
    if max_shard_size ~= nil then
        assert(type(max_shard_size) == "number" and max_shard_size >= 1 and max_shard_size < 2^53
            and max_shard_size % 1 == 0,
            "GPT-2 save_pretrained max_shard_size must be a positive exact integer")
    end
    local weight_path = directory .. "/" .. weights
    local write_options = { overwrite = options.overwrite }
    if max_shard_size ~= nil then write_options.max_shard_size = max_shard_size end
    local token_fields = ""
    for _, field in ipairs({ "bos_token_id", "eos_token_id", "pad_token_id" }) do
        if config[field] ~= nil then
            token_fields = token_fields .. string.format('"%s":%d,', field, config[field])
        end
    end
    local architecture_fields = ""
    if config.architectures ~= nil then
        local entries = {}
        for index, entry in ipairs(config.architectures) do entries[index] = json.quote(entry) end
        architecture_fields = '"architectures":[' .. table.concat(entries, ",") .. '],'
    end
    local boolean = function(value) return value and "true" or "false" end
    local config_content = string.format(
        '{"model_type":"gpt2","vocab_size":%d,"n_positions":%d,"n_ctx":%d,"n_embd":%d,"n_layer":%d,"n_head":%d,"n_inner":%d,"activation_function":"%s","layer_norm_epsilon":%.17g,"resid_pdrop":%.17g,"embd_pdrop":%.17g,"attn_pdrop":%.17g,"scale_attn_weights":%s,"scale_attn_by_inverse_layer_idx":%s,"reorder_and_upcast_attn":%s,"tie_word_embeddings":%s,"initializer_range":%.17g,"torch_dtype":"%s",%s%s"context":%d}',
        config.vocab_size, config.max_positions, config.max_positions, config.hidden_size,
        config.num_layers, config.num_heads, config.intermediate_size, config.activation_function,
        config.layer_norm_epsilon, config.resid_pdrop, config.embd_pdrop, config.attn_pdrop,
        boolean(config.scale_attn_weights), boolean(config.scale_attn_by_inverse_layer_idx),
        boolean(config.reorder_and_upcast_attn), boolean(config.tie_word_embeddings),
        config.initializer_range or 0.02, config.dtype or "float32", token_fields,
        architecture_fields, config.context)
    local config_path = directory .. "/config.json"
    local config_destination = checkpoint_file.destination(config_path)
    local outputs = { config_destination }
    local weight_destination = checkpoint_file.destination(weight_path)
    outputs[#outputs + 1] = weight_destination
    if weight_path:lower():sub(-23) == ".safetensors.index.json" then
        local parent, filename = weight_destination:match("^(.*)/([^/]+)$")
        local stem = filename:sub(1, #filename - 23)
        assert(stem ~= "", "GPT-2 sharded weights filename must include a prefix")
        local names = {}
        for name in pairs(cpu_tensors) do names[#names + 1] = name end
        table.sort(names)
        local shard_count, current = 0, nil
        local limit = max_shard_size or 10 * 1024 * 1024 * 1024
        for _, name in ipairs(names) do
            local value = cpu_tensors[name]
            local state = assert(tensor.state(value), "GPT-2 checkpoint entry is not a tensor: " .. name)
            local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
            if current == nil or (current > 0 and current + bytes > limit) then
                shard_count, current = shard_count + 1, bytes
            else
                current = current + bytes
            end
        end
        assert(shard_count > 0, "GPT-2 save_pretrained requires at least one tensor")
        for index = 1, shard_count do
            outputs[#outputs + 1] = ("%s/%s-%05d-of-%05d.safetensors")
                :format(parent, stem, index, shard_count)
        end
    end
    for _, path in ipairs(outputs) do
        assert(not checkpoint_file.is_directory(path), "GPT-2 output path is a directory: " .. path)
        if not options.overwrite then checkpoint_file.require_new(path) end
    end
    model_directory.publish(directory, options.overwrite == true,
        function(staging)
            if options.weights == nil and max_shard_size ~= nil then
                assert(not checkpoint_file.exists(staging .. "/model.safetensors"),
                    "GPT-2 sharded export requires a directory without model.safetensors")
            end
            local staged_config = staging .. "/config.json"
            local staged_weight = model_directory.output(staging, weights)
            checkpoint_file.atomic_write(staged_config, function(file)
                assert(file:write(config_content))
                assert(file:flush())
                sm.checkpoint.write_tensors(staged_weight, cpu_tensors, write_options)
            end, options.overwrite == true, true)
        end)
    return weight_path
end

local function load_pretrained(directory, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-2 from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown GPT-2 from_pretrained option: " .. tostring(key))
    end
    local config = gpt2.config_from_hf(json.decode(read_file(directory .. "/config.json")))
    if options.context ~= nil then
        assert(type(options.context) == "number" and options.context >= 1 and options.context <= config.max_positions
            and options.context % 1 == 0, "GPT-2 context must be a positive integer within n_positions")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "GPT-2 dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "GPT-2 weights not found in " .. directory)
    end
    local path = directory .. "/" .. weights
    local file = assert(io.open(path, "rb"), "cannot read GPT-2 weights: " .. path)
    file:close()
    local model = gpt2.new(config, options.device)
    return gpt2.load_hf_weights(model, path)
end

function gpt2.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-2 directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return gpt2
