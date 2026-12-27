-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Minimal GPT-Neo decoder for the pretrained roneneldan/TinyStories-1M checkpoint.
-- Global and sliding-window local attention layers follow HuggingFace GPT-Neo;
-- GPT-Neo attention is unscaled (scale=1). Local layers use a causal window of
-- window_size tokens and support contexts up to max_positions.

local sm = require("snowmoon")
local model_directory = require("snowmoon.core.model_directory")
local capture = require("snowmoon.core.capture")
local files = require("snowmoon.core.checkpoint_file")
local nn = sm.nn
local Module = nn.Module
local binding = require("snowmoon.nn.parameter_binding")
local json = require("snowmoon.core.json")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local gpt_neo = {}

local function optional_token_id(value, label)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
        label .. " must be a non-negative exact integer")
    return value
end

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function local_mask(offset, time, window, device)
    local total = offset + time
    local queries = sm.arange(offset + 1, offset + time + 1,
        { device = device, dtype = "int32" }):reshape({ time, 1 }):cast("float32")
    local keys = sm.arange(1, total + 1,
        { device = device, dtype = "int32" }):reshape({ 1, total }):cast("float32")
    local earliest = queries - (window - 1)
    local blocked = keys:lt(earliest) + keys:gt(queries)
    return blocked
end

local function can_fuse_inference(value, weights)
    if value:device() ~= "cuda" or capture.current()
        or registry.forward_active() or registry.higher_order() or tape.tracks(value) then
        return false
    end
    if value:dtype() ~= "float32" then return false end
    for _, weight in ipairs(weights) do
        if weight == nil or tape.tracks(weight)
            or (tensor.state(weight) and weight:dtype() ~= "float32") then
            return false
        end
    end
    return true
end

local function attention_forward(self, hidden, cache, mask, residual)
    local shape = hidden:shape()
    local batch, time = shape[1], shape[2]
    assert(#shape == 3 and batch > 0 and time > 0 and shape[3] == self.width,
        "GPT-Neo attention expects [batch, time, width]")
    local options = { causal = true, scale = 1 }
    if cache ~= nil then options.cache = cache end
    if mask ~= nil then options.attention_mask = mask end
    local function heads(value)
        return value:reshape({ batch, time, self.heads, self.depth }):transpose(2, 3)
    end
    local query, key, value = heads(self.q_proj(hidden)), heads(self.k_proj(hidden)), heads(self.v_proj(hidden))
    local attended = nn.scaled_dot_product_attention(query, key, value, options)
    if attended:dtype() ~= hidden:dtype() then attended = attended:cast(hidden:dtype()) end
    attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, self.width })
    if residual ~= nil and self.out_proj.bias ~= nil then
        local projected = attended:matmul(self.out_proj.weight:transpose(1, 2))
        return registry.call("add3", projected, residual, self.out_proj.bias)
    end
    return self.out_proj(attended)
end

local function activation(self, value)
    if self.activation_function == "relu" then return nn.relu(value) end
    if self.activation_function == "gelu" then return nn.gelu(value, "none") end
    if self.activation_function == "silu" then return nn.silu(value) end
    return nn.gelu(value)
end

local function block_forward(self, hidden, cache, mask)
    if tensor.state(hidden) and hidden:dtype() == "bfloat16" then
        return block_forward(self, hidden:cast("float32"), cache, mask):cast("bfloat16")
    end
    local residual = hidden
    local fused = self.attention.out_proj.bias ~= nil and self.c_proj.bias ~= nil
        and can_fuse_inference(hidden, { self.attention.out_proj.weight, self.attention.out_proj.bias,
            self.c_proj.weight, self.c_proj.bias })
    if fused then
        local attended = self.attention(self.ln_1(hidden), cache, mask, residual)
        local projected = activation(self, self.c_fc(self.ln_2(attended))):matmul(self.c_proj.weight:transpose(1, 2))
        return registry.call("add3", projected, attended, self.c_proj.bias)
    end
    hidden = residual + self.attention(self.ln_1(hidden), cache, mask)
    return hidden + self.c_proj(activation(self, self.c_fc(self.ln_2(hidden))))
end

local function forward(self, input, options)
    local shape = input:shape()
    local batch, time = shape[1], shape[2]
    assert(#shape == 2 and batch > 0 and time > 0,
        "GPT-Neo expects one-based token IDs shaped [batch, time]")
    local caches, padding_mask, position_ids, last_logits_only
    if options ~= nil then
        assert(type(options) == "table", "GPT-Neo forward options must be a table")
        for key in pairs(options) do
            assert(key == "caches" or key == "padding_mask" or key == "position_ids" or key == "last_logits_only",
                "unknown GPT-Neo forward option: " .. tostring(key))
        end
        caches, padding_mask, position_ids = options.caches, options.padding_mask, options.position_ids
        last_logits_only = options.last_logits_only
        assert(last_logits_only == nil or type(last_logits_only) == "boolean",
            "GPT-Neo last_logits_only must be a boolean")
        if caches ~= nil then
            assert(type(caches) == "table" and #caches == #self._blocks,
                "GPT-Neo caches must provide one KVCache per layer")
            for index = 1, #caches do
                assert(caches[index] ~= nil and caches[index]:capacity() >= self.context,
                    "GPT-Neo cache " .. index .. " capacity must cover the model context")
            end
        end
    end
    local offset = 0
    if caches then
        offset = caches[1]:length()
        for index = 2, #self._blocks do
            assert(caches[index]:length() == offset, "GPT-Neo caches must have equal populated lengths")
        end
    end
    local total = offset + time
    assert(total <= self.context, "GPT-Neo sequence exceeds the model context")
    if padding_mask ~= nil then
        local state = tensor.state(padding_mask)
        assert(state and state.buffer.device == input:device()
            and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"),
            "GPT-Neo padding_mask must be an FP32 tensor on the input device (or FP64)")
        assert(#state.shape == 2 and state.shape[1] == batch and state.shape[2] == total,
            "GPT-Neo padding_mask expects [batch, total_length]")
    end
    if position_ids ~= nil then
        local state = tensor.state(position_ids)
        assert(state and state.buffer.device == input:device()
            and (state.buffer.dtype == "int32" or state.buffer.dtype == "int64"),
            "GPT-Neo position_ids must be an integer tensor on the input device")
        assert(#state.shape == 2 and state.shape[1] == batch and state.shape[2] == time,
            "GPT-Neo position_ids expects [batch, time]")
    end
    local positions = position_ids or self.position_ids:slice(1, offset + 1, offset + time)
    local hidden
    if tensor.state(self.wte.weight).buffer.dtype == "bfloat16" then
        hidden = self.wte(input):cast("float32") + self.wpe(positions):cast("float32")
    else
        hidden = self.wte(input) + self.wpe(positions)
    end
    local window_mask
    if total > self.window_size then
        for index = 1, #self._blocks do
            if self._blocks[index].is_local then
                window_mask = local_mask(offset, time, self.window_size, input:device())
                break
            end
        end
    end
    local padding_blocked
    if padding_mask ~= nil then
        local valid = padding_mask:eq(0):contiguous()
        local valid_current = valid:slice(2, offset + 1, total):contiguous()
        padding_blocked = (1 - valid_current):reshape({ batch, time, 1 })
            + (1 - valid):reshape({ batch, 1, total })
    end
    local hidden_format = tensor.state(hidden).buffer.dtype
    if padding_blocked ~= nil and padding_blocked:dtype() ~= hidden_format then
        padding_blocked = padding_blocked:cast(hidden_format)
    end
    local local_blocked = padding_blocked
    if window_mask ~= nil then
        if window_mask:dtype() ~= hidden_format then window_mask = window_mask:cast(hidden_format) end
        if local_blocked ~= nil then
            local_blocked = local_blocked + window_mask:reshape({ 1, time, total })
        else
            local_blocked = window_mask
        end
    end
    for index = 1, #self._blocks do
        local block = self._blocks[index]
        local mask = block.is_local and local_blocked or padding_blocked
        hidden = block(hidden, caches and caches[index] or nil, mask)
    end
    if last_logits_only and time > 1 then hidden = hidden:slice(2, time, time) end
    return self.lm_head(self.ln_f(hidden))
end

function gpt_neo.new(config, device)
    assert(type(config) == "table", "GPT-Neo config must be a table")
    local fields = { vocab_size = true, hidden_size = true, num_heads = true, num_layers = true,
        max_positions = true, window_size = true, context = true, layer_norm_epsilon = true,
        seed = true, attention_layers = true, tie_word_embeddings = true, activation_function = true,
        intermediate_size = true, dtype = true, bos_token_id = true, eos_token_id = true, pad_token_id = true,
        architectures = true, initializer_range = true }
    binding.options(config, fields, "GPT-Neo")
    local vocab_size = positive_integer(config.vocab_size, "GPT-Neo vocab_size")
    local hidden_size = positive_integer(config.hidden_size, "GPT-Neo hidden_size")
    local num_heads = positive_integer(config.num_heads, "GPT-Neo num_heads")
    local num_layers = positive_integer(config.num_layers, "GPT-Neo num_layers")
    local max_positions = positive_integer(config.max_positions, "GPT-Neo max_positions")
    local window_size = positive_integer(config.window_size or max_positions, "GPT-Neo window_size")
    local context = config.context == nil and max_positions or config.context
    positive_integer(context, "GPT-Neo context")
    assert(hidden_size % num_heads == 0, "GPT-Neo hidden_size must be divisible by num_heads")
    assert(context <= max_positions, "GPT-Neo context must not exceed max_positions")
    local attention_layers = {}
    if config.attention_layers ~= nil then
        assert(type(config.attention_layers) == "table" and #config.attention_layers == num_layers,
            "GPT-Neo attention_layers must provide one global/local entry per layer")
        for index = 1, num_layers do
            local kind = config.attention_layers[index]
            assert(kind == "global" or kind == "local",
                "GPT-Neo attention_layers entries must be 'global' or 'local'")
            attention_layers[index] = kind
        end
    else
        for index = 1, num_layers do attention_layers[index] = "global" end
    end
    local epsilon = config.layer_norm_epsilon == nil and 1e-5 or config.layer_norm_epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "GPT-Neo layer_norm_epsilon must be positive and finite")
    local tie_word_embeddings = config.tie_word_embeddings == true
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-Neo dtype must be float32, float64, or bfloat16")
    local activation_function = config.activation_function or "gelu_new"
    if activation_function == "gelu_pytorch_tanh" then activation_function = "gelu_new" end
    assert(activation_function == "gelu_new" or activation_function == "gelu"
        or activation_function == "relu" or activation_function == "silu",
        "GPT-Neo activation_function must be 'gelu_new', 'gelu', 'gelu_pytorch_tanh', 'relu', or 'silu'")
    local intermediate_size = config.intermediate_size == nil and 4 * hidden_size
        or positive_integer(config.intermediate_size, "GPT-Neo intermediate_size")
    local bos_id = optional_token_id(config.bos_token_id, "GPT-Neo bos_token_id")
    local eos_id = optional_token_id(config.eos_token_id, "GPT-Neo eos_token_id")
    local pad_id = optional_token_id(config.pad_token_id, "GPT-Neo pad_token_id")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "GPT-Neo architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "GPT-Neo architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "GPT-Neo initializer_range must be positive and finite")
    local seed = config.seed == nil and 1 or positive_integer(config.seed, "GPT-Neo seed")

    local wte = nn.Embedding(vocab_size, hidden_size, { seed = seed + 1, device = device, dtype = format })
    local wpe = nn.Embedding(max_positions, hidden_size, { seed = seed + 2, device = device, dtype = format })
    local blocks = {}
    local model = Module(forward)
    model:register_module("wte", wte):register_module("wpe", wpe)
    for index = 1, num_layers do
        local block = Module(block_forward)
        local offset = seed + index * 100
        local attention = Module(attention_forward)
        attention:register_module("q_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 4, device = device, bias = false, dtype = format }))
        attention:register_module("k_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 5, device = device, bias = false, dtype = format }))
        attention:register_module("v_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 6, device = device, bias = false, dtype = format }))
        attention:register_module("out_proj", nn.Linear(hidden_size, hidden_size,
            { seed = offset + 7, device = device, bias = true, dtype = format }))
        attention.width, attention.heads, attention.depth = hidden_size, num_heads, hidden_size / num_heads
        local ln_1 = nn.LayerNorm(hidden_size, { epsilon = epsilon, device = device, dtype = format })
        local ln_2 = nn.LayerNorm(hidden_size, { epsilon = epsilon, device = device, dtype = format })
        local c_fc = nn.Linear(hidden_size, intermediate_size, { seed = offset + 2, device = device, dtype = format })
        local c_proj = nn.Linear(intermediate_size, hidden_size, { seed = offset + 3, device = device, dtype = format })
        block:register_module("ln_1", ln_1):register_module("attention", attention)
            :register_module("ln_2", ln_2):register_module("c_fc", c_fc):register_module("c_proj", c_proj)
        rawset(block, "is_local", attention_layers[index] == "local")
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
    rawset(model, "window_size", window_size)
    rawset(model, "config", {
        vocab_size = vocab_size, hidden_size = hidden_size, num_heads = num_heads, num_layers = num_layers,
        max_positions = max_positions, window_size = window_size, context = context,
        layer_norm_epsilon = epsilon, attention_layers = attention_layers,
        tie_word_embeddings = tie_word_embeddings, activation_function = activation_function,
        intermediate_size = intermediate_size, dtype = format,
        bos_token_id = bos_id, eos_token_id = eos_id, pad_token_id = pad_id,
        architectures = architectures, initializer_range = initializer_range,
    })
    return model
end

local function copy_parameter(target, source, label)
    assert(source ~= nil, "missing checkpoint tensor: " .. label)
    local target_state, source_state = tensor.state(target), tensor.state(source)
    assert(target_state and source_state, "GPT-Neo checkpoint entry is not a tensor: " .. label)
    assert(source_state.buffer.dtype == "float32" or source_state.buffer.dtype == "float64"
        or source_state.buffer.dtype == "bfloat16",
        "GPT-Neo checkpoint tensor must be float32, float64, or bfloat16: " .. label)
    local same_shape = #target_state.shape == #source_state.shape
    if same_shape then
        for axis = 1, #target_state.shape do
            if target_state.shape[axis] ~= source_state.shape[axis] then same_shape = false break end
        end
    end
    assert(same_shape, "GPT-Neo checkpoint shape mismatch: " .. label)
    sm.no_grad(function()
        local destination_device = target_state.buffer.device
        local value = source_state.buffer.device == destination_device and source or source:to(destination_device)
        if value:dtype() ~= target_state.buffer.dtype then value = value:cast(target_state.buffer.dtype) end
        target:copy_(value)
    end)
end

function gpt_neo.load_hf_weights(model, path_or_tensors)
    local config = assert(rawget(model, "config"), "expected a GPT-Neo model")
    local tensors = path_or_tensors
    if type(path_or_tensors) == "string" then
        tensors = sm.checkpoint.read_tensors(path_or_tensors)
    end
    assert(type(tensors) == "table", "GPT-Neo weights must be a tensor table or Safetensors path")
    local used = {}
    local function take(key)
        used[key] = true
        return assert(tensors[key], "missing HF GPT-Neo tensor: " .. key)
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
        copy_parameter(block.attention.q_proj.weight,
            take(prefix .. ".attn.attention.q_proj.weight"), prefix .. ".q_proj.weight")
        copy_parameter(block.attention.k_proj.weight,
            take(prefix .. ".attn.attention.k_proj.weight"), prefix .. ".k_proj.weight")
        copy_parameter(block.attention.v_proj.weight,
            take(prefix .. ".attn.attention.v_proj.weight"), prefix .. ".v_proj.weight")
        copy_parameter(block.attention.out_proj.weight,
            take(prefix .. ".attn.attention.out_proj.weight"), prefix .. ".out_proj.weight")
        copy_parameter(block.attention.out_proj.bias,
            take(prefix .. ".attn.attention.out_proj.bias"), prefix .. ".out_proj.bias")
        copy_parameter(block.c_fc.weight, take(prefix .. ".mlp.c_fc.weight"), prefix .. ".mlp.c_fc.weight")
        copy_parameter(block.c_fc.bias, take(prefix .. ".mlp.c_fc.bias"), prefix .. ".mlp.c_fc.bias")
        copy_parameter(block.c_proj.weight, take(prefix .. ".mlp.c_proj.weight"), prefix .. ".mlp.c_proj.weight")
        copy_parameter(block.c_proj.bias, take(prefix .. ".mlp.c_proj.bias"), prefix .. ".mlp.c_proj.bias")
    end
    copy_parameter(model.ln_f.weight, take("transformer.ln_f.weight"), "transformer.ln_f.weight")
    copy_parameter(model.ln_f.bias, take("transformer.ln_f.bias"), "transformer.ln_f.bias")
    if tensors["lm_head.bias"] ~= nil then
        assert(false, "GPT-Neo checkpoint lm_head must not have a bias")
    end
    if tensors["lm_head.weight"] ~= nil then
        copy_parameter(model.lm_head.weight, take("lm_head.weight"), "lm_head.weight")
    elseif not config.tie_word_embeddings then
        -- HuggingFace Safetensors may omit a tied output head; copy the embedding source.
        copy_parameter(model.lm_head.weight, take("transformer.wte.weight"),
            "transformer.wte.weight (tied lm_head)")
    end
    for key in pairs(tensors) do
        assert(used[key], "unexpected HF GPT-Neo tensor: " .. tostring(key))
    end
    return model
end

function gpt_neo.hf_tensors(model)
    local config = assert(rawget(model, "config"), "expected a GPT-Neo model")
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
        put(prefix .. ".attn.attention.q_proj.weight", block.attention.q_proj.weight)
        put(prefix .. ".attn.attention.k_proj.weight", block.attention.k_proj.weight)
        put(prefix .. ".attn.attention.v_proj.weight", block.attention.v_proj.weight)
        put(prefix .. ".attn.attention.out_proj.weight", block.attention.out_proj.weight)
        put(prefix .. ".attn.attention.out_proj.bias", block.attention.out_proj.bias)
        put(prefix .. ".mlp.c_fc.weight", block.c_fc.weight)
        put(prefix .. ".mlp.c_fc.bias", block.c_fc.bias)
        put(prefix .. ".mlp.c_proj.weight", block.c_proj.weight)
        put(prefix .. ".mlp.c_proj.bias", block.c_proj.bias)
    end
    put("transformer.ln_f.weight", model.ln_f.weight)
    put("transformer.ln_f.bias", model.ln_f.bias)
    if not config.tie_word_embeddings then put("lm_head.weight", model.lm_head.weight) end
    return tensors
end

function gpt_neo.config_from_hf(config)
    assert(type(config) == "table", "HF GPT-Neo config must be a table")
    assert(config.model_type == "gpt_neo", "expected a gpt_neo HuggingFace config")
    local activation_function = config.activation_function or "gelu_new"
    if activation_function == "gelu_pytorch_tanh" then activation_function = "gelu_new" end
    assert(activation_function == "gelu_new" or activation_function == "gelu" or activation_function == "relu"
        or activation_function == "silu",
        "expected gelu_new, gelu, gelu_pytorch_tanh, relu, or silu activation")
    assert(config.attention_dropout == 0 and config.resid_dropout == 0 and config.embed_dropout == 0,
        "unsupported GPT-Neo dropout config")
    local intermediate_size = config.intermediate_size
    if intermediate_size == json.null then intermediate_size = nil end
    if intermediate_size ~= nil then
        intermediate_size = positive_integer(intermediate_size, "GPT-Neo intermediate_size")
    end
    local layers
    if config.attention_layers ~= nil then
        layers = {}
        for index, kind in ipairs(config.attention_layers) do layers[index] = kind end
        assert(#layers == config.num_layers, "GPT-Neo attention_layers length must match num_layers")
    elseif config.attention_types ~= nil then
        layers = {}
        for _, group in ipairs(config.attention_types) do
            local pattern, count = group[1], group[2]
            assert(type(pattern) == "table" and #pattern > 0,
                "GPT-Neo attention_types pattern must be nonempty")
            assert(type(count) == "number" and count >= 1 and count % 1 == 0,
                "GPT-Neo attention_types repeat count must be a positive exact integer")
            for _ = 1, count do
                for _, kind in ipairs(pattern) do layers[#layers + 1] = kind end
            end
        end
        assert(#layers >= config.num_layers, "GPT-Neo attention_types does not cover num_layers")
        for index = #layers, config.num_layers + 1, -1 do layers[index] = nil end
    end
    assert(config.tie_word_embeddings == nil or type(config.tie_word_embeddings) == "boolean",
        "GPT-Neo tie_word_embeddings must be a boolean")
    local bos_id = optional_token_id(config.bos_token_id, "GPT-Neo bos_token_id")
    local eos_id = optional_token_id(config.eos_token_id, "GPT-Neo eos_token_id")
    local pad_id = optional_token_id(config.pad_token_id, "GPT-Neo pad_token_id")
    local architectures
    if config.architectures ~= nil and config.architectures ~= json.null then
        assert(type(config.architectures) == "table", "GPT-Neo architectures must be a dense array of strings")
        architectures = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry ~= "", "GPT-Neo architectures entries must be nonempty strings")
            architectures[index] = entry
        end
    end
    local initializer_range = config.initializer_range
    if initializer_range == nil or initializer_range == json.null then initializer_range = 0.02 end
    assert(type(initializer_range) == "number" and initializer_range > 0 and initializer_range < math.huge,
        "GPT-Neo initializer_range must be positive and finite")
    local format = config.dtype or config.torch_dtype
    if format == json.null then format = nil end
    if format == nil then format = "float32" end
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "GPT-Neo dtype must be float32, float64, or bfloat16")
    return {
        vocab_size = config.vocab_size, hidden_size = config.hidden_size, num_heads = config.num_heads,
        num_layers = config.num_layers, max_positions = config.max_position_embeddings,
        window_size = config.window_size, context = config.context,
        layer_norm_epsilon = config.layer_norm_epsilon, attention_layers = layers,
        tie_word_embeddings = config.tie_word_embeddings ~= false,
        activation_function = activation_function,
        intermediate_size = intermediate_size, dtype = format,
        bos_token_id = bos_id, eos_token_id = eos_id, pad_token_id = pad_id,
        architectures = architectures, initializer_range = initializer_range,
    }
end

function gpt_neo.save_pretrained(model, directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-Neo directory must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-Neo save_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "weights" or key == "max_shard_size" or key == "overwrite",
            "unknown GPT-Neo save_pretrained option: " .. tostring(key))
    end
    local config = assert(rawget(model, "config"), "expected a GPT-Neo model")
    local tensors = gpt_neo.hf_tensors(model)
    local cpu_tensors = {}
    for key, value in pairs(tensors) do
        cpu_tensors[key] = value:device() == "cpu" and value or value:to("cpu")
    end
    local weights = options.weights or (options.max_shard_size ~= nil and "model.safetensors.index.json" or "model.safetensors")
    assert(type(weights) == "string" and weights ~= "", "GPT-Neo save_pretrained weights must be a nonempty path")
    local weight_path = directory .. "/" .. weights
    local config_path = files.destination(directory .. "/config.json")
    assert(files.destination(weight_path) ~= config_path, "GPT-Neo weights and config must have distinct paths")
    assert(not files.is_directory(config_path), "GPT-Neo output path is a directory: " .. config_path)
    if options.overwrite ~= true then files.require_new(config_path) end
    local write_options = { overwrite = options.overwrite }
    if options.max_shard_size ~= nil then write_options.max_shard_size = options.max_shard_size end
    local layers = {}
    for _, kind in ipairs(config.attention_layers) do layers[#layers + 1] = '"' .. kind .. '"' end
    local tie = config.tie_word_embeddings and "true" or "false"
    local token_fields = ""
    for _, field in ipairs({ "bos_token_id", "eos_token_id", "pad_token_id" }) do
        if config[field] ~= nil then token_fields = token_fields .. string.format('"%s":%d,', field, config[field]) end
    end
    local arch_fields = ""
    if config.architectures ~= nil then
        local entries = {}
        for index, entry in ipairs(config.architectures) do
            assert(type(entry) == "string" and entry:match("^[%w_%.%-]+$"),
                "GPT-Neo architecture names must be plain identifiers")
            entries[index] = '"' .. entry .. '"'
        end
        arch_fields = '"architectures":[' .. table.concat(entries, ",") .. '],'
    end
    local content = string.format(
        '{"model_type":"gpt_neo","vocab_size":%d,"hidden_size":%d,"num_heads":%d,"num_layers":%d,"max_position_embeddings":%d,"window_size":%d,"context":%d,"intermediate_size":%d,"activation_function":"%s","attention_dropout":0,"resid_dropout":0,"embed_dropout":0,"layer_norm_epsilon":%.17g,"attention_layers":[%s],%s"initializer_range":%.17g,%s"tie_word_embeddings":%s,"torch_dtype":"%s"}',
        config.vocab_size, config.hidden_size, config.num_heads, config.num_layers,
        config.max_positions, config.window_size, config.context, config.intermediate_size,
        config.activation_function, config.layer_norm_epsilon, table.concat(layers, ","), token_fields,
        config.initializer_range or 0.02, arch_fields, tie, config.dtype or "float32")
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

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot read GPT-Neo file: " .. path)
    local content = file:read("*a")
    file:close()
    return content
end

local function load_pretrained(directory, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "GPT-Neo from_pretrained options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "context" or key == "seed" or key == "weights" or key == "dtype",
            "unknown GPT-Neo from_pretrained option: " .. tostring(key))
    end
    local config = gpt_neo.config_from_hf(json.decode(read_file(directory .. "/config.json")))
    if options.context ~= nil then
        assert(positive_integer(options.context, "GPT-Neo context") <= config.max_positions,
            "GPT-Neo context cannot exceed max_positions")
        config.context = options.context
    end
    if options.seed ~= nil then config.seed = options.seed end
    if options.dtype ~= nil then
        assert(options.dtype == "float32" or options.dtype == "float64" or options.dtype == "bfloat16",
            "GPT-Neo dtype must be float32, float64, or bfloat16")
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
        assert(weights ~= nil, "GPT-Neo weights not found in " .. directory)
    end
    local path = directory .. "/" .. weights
    local file = assert(io.open(path, "rb"), "cannot read GPT-Neo weights: " .. path)
    file:close()
    local model = gpt_neo.new(config, options.device)
    return gpt_neo.load_hf_weights(model, path)
end

function gpt_neo.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "", "GPT-Neo directory must be a nonempty string")
    return model_directory.read(directory, load_pretrained, options)
end

return gpt_neo
