-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Linear = require("snowmoon.nn.linear").new
local Module = require("snowmoon.nn.module")
local attention = require("snowmoon.nn.scaled_dot_product_attention")
local scope_mask = require("snowmoon.ops.composites.attention_scope")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local tiled_attention = require("snowmoon.ops.composites.tiled_attention")
local layout = require("snowmoon.core.layout")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local function packed(value, shape)
    local state = tensor.state(value)
    local contiguous = layout.is_contiguous(state) and value or value:to(state.buffer.device)
    return contiguous:reshape(shape)
end

local function head(components, component)
    return components:select(3, component):permute({ 1, 3, 2, 4 })
end

local function forward_options(options, seed)
    assert(seed == nil, "Attention forward options take seed in the table")
    for key in pairs(options) do
        assert(key == "dropout" or key == "seed" or key == "padding_mask" or key == "attention_mask" or key == "cache",
            "unknown Attention forward option: " .. tostring(key))
    end
    return options.dropout, options.seed, options.padding_mask, options.attention_mask, options.cache
end

local function mask_state(mask, device, name)
    local state = tensor.state(mask)
    assert(state and state.buffer.device == device
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"),
        "Attention " .. name .. " must be an FP32 or FP64 tensor on the input device")
    return state
end

local function visibility(input, causal, padding_mask, attention_mask, batch, time, window_size, sink_tokens)
    local device = input:device()
    local allowed
    if window_size ~= nil then
        allowed = scope_mask(input, time, time, 0, window_size, sink_tokens or 0):reshape({ 1, time, time })
    else
        allowed = causal:shape()[1] == time and causal or causal:slice(1, 1, time):slice(2, 1, time)
    end
    local valid
    if padding_mask ~= nil then
        local shape = mask_state(padding_mask, device, "padding_mask").shape
        assert(#shape == 2 and shape[1] == batch and shape[2] == time,
            "Attention padding_mask expects [batch, time]")
        valid = padding_mask:eq(0)
        allowed = allowed * valid:reshape({ batch, 1, time })
    end
    if attention_mask ~= nil then
        local shape = mask_state(attention_mask, device, "attention_mask").shape
        local shared = #shape == 2 and shape[1] == time and shape[2] == time
        assert(shared or (#shape == 3 and shape[1] == batch and shape[2] == time and shape[3] == time),
            "Attention attention_mask expects [time, time] or [batch, time, time]")
        local pairwise = attention_mask:eq(0):reshape({ shared and 1 or batch, time, time })
        allowed = allowed * pairwise
    end
    local active = op("lt", 0, allowed:sum(3, true))
    if valid then active = active * valid:reshape({ batch, time, 1 }) end
    return allowed:reshape({ allowed:shape()[1], 1, time, time }), active, valid
end

local function project(self, attended, batch, time, width, shape)
    return self._project(packed(attended:permute({ 1, 3, 2, 4 }), { batch * time, width })):reshape(shape)
end

local function forward(self, input, dropout, seed)
    if tensor.state(input) and input:dtype() == "bfloat16" then
        return forward(self, input:cast("float32"), dropout, seed):cast("bfloat16")
    end
    local shape = input:shape()
    local batch, time, device = shape[1], shape[2], input:device()
    local format = input:dtype()
    local width, heads, depth, context = self._width, self._heads, self._depth, self._context
    assert(#shape == 3 and batch > 0 and time > 0 and time <= context and shape[3] == width,
        "Attention expects [batch, time, width] within its context")
    local padding_mask, attention_mask, cache
    if type(dropout) == "table" and getmetatable(dropout) == nil then
        dropout, seed, padding_mask, attention_mask, cache = forward_options(dropout, seed)
    end
    local offset = 0
    if cache ~= nil then
        assert(self._causal_flag, "cached Attention requires causal attention")
        assert((dropout == nil or dropout == 0) and seed == nil,
            "cached Attention requires zero dropout and no seed")
        offset = cache:length()
        assert(offset + time <= context, "KV cache sequence exceeds Attention context")
    end
    local compact_cache = cache ~= nil and cache:window_size() ~= nil
    if compact_cache then
        assert(self._window_size ~= nil, "compact KV cache requires Attention window_size")
        assert(padding_mask == nil and attention_mask == nil,
            "Attention compact KV cache does not support padding_mask or attention_mask")
    end
    local allowed, active, valid
    local cached_mask, cached_active, valid_current
    if padding_mask ~= nil or attention_mask ~= nil
        or (self._window_size ~= nil and not compact_cache) then
        if cache ~= nil then
            local total = offset + time
            local region
            if self._window_size ~= nil then
                region = scope_mask(self._causal, time, total, offset, self._window_size,
                    self._sink_tokens or 0):reshape({ 1, time, total })
            else
                region = self._causal:slice(1, offset + 1, offset + time):slice(2, 1, total)
            end
            cached_mask = region
            if padding_mask ~= nil then
                local mask_shape = mask_state(padding_mask, device, "padding_mask").shape
                assert(#mask_shape == 2 and mask_shape[1] == batch and mask_shape[2] == total,
                    "Attention cached padding_mask expects [batch, total_length]")
                local valid_all = padding_mask:eq(0):contiguous()
                valid_current = valid_all:slice(2, offset + 1, total):contiguous()
                cached_mask = cached_mask * valid_all:reshape({ batch, 1, total })
                -- Remove padded values from the current chunk before projection.
                input = op("where", valid_current:reshape({ batch, time, 1 }), input, 0)
            end
            if attention_mask ~= nil then
                local mask_shape = mask_state(attention_mask, device, "attention_mask").shape
                local shared = #mask_shape == 2 and mask_shape[1] == time and mask_shape[2] == total
                assert(shared or (#mask_shape == 3 and mask_shape[1] == batch
                    and mask_shape[2] == time and mask_shape[3] == total),
                    "Attention cached attention_mask expects [time, total_length] or [batch, time, total_length]")
                local pairwise = attention_mask:eq(0):contiguous():reshape({ shared and 1 or batch, time, total })
                cached_mask = cached_mask * pairwise
            end
            cached_active = op("lt", 0, cached_mask:sum(3, true))
            if valid_current then
                cached_active = cached_active * valid_current:reshape({ batch, time, 1 })
            end
            -- scaled_dot_product_attention masks use zero for masked positions.
            cached_mask = 1 - cached_mask
            if cached_mask:dtype() ~= format then cached_mask = cached_mask:cast(format) end
        else
            allowed, active, valid = visibility(input, self._causal, padding_mask, attention_mask, batch, time,
                self._window_size, self._sink_tokens)
            -- Remove padded values before projection, including NaN or infinity in unused input slots.
            if valid then input = op("where", valid:reshape({ batch, time, 1 }), input, 0) end
        end
    elseif not self._causal_flag then
        allowed = self._causal:shape()[1] == time and self._causal
            or self._causal:slice(1, 1, time):slice(2, 1, time)
        allowed = allowed:contiguous():reshape({ 1, 1, time, time })
    end
    local components = self._qkv(packed(input, { batch * time, width })):reshape({ batch, time, 3, heads, depth })
    local query, key, value = head(components, 1), head(components, 2), head(components, 3)
    if cache ~= nil then
        if cached_mask ~= nil then
            local attended = attention.run(query, key, value, {
                causal = true, cache = cache, attention_mask = cached_mask,
            })
            local output = project(self, attended, batch, time, width, shape)
            return op("where", cached_active, output, 0)
        end
        if compact_cache then
            local attended = attention.run(query, key, value, {
                causal = true, cache = cache, window_size = self._window_size,
                sink_tokens = self._sink_tokens,
            })
            return project(self, attended, batch, time, width, shape)
        end
        return attention.cached(query, key, value, cache, function(attended)
            return project(self, attended, batch, time, width, shape)
        end)
    end
    local divisor = math.sqrt(depth)
    local attended
    if self._causal_flag then
        if allowed then
            local rows = active:reshape({ active:shape()[1], 1, time, 1 })
            attended = attention.apply(query, key, value, {
                allowed = allowed, rows = rows, divisor = divisor, dropout = dropout, seed = seed,
            })
        else
            attended = self._scaled_attention(query, key, value, self._causal, divisor, dropout, seed)
        end
    else
        local rows = active and active:reshape({ active:shape()[1], 1, time, 1 })
        attended = attention.apply(query, key, value, {
            allowed = allowed, rows = rows, divisor = divisor, dropout = dropout, seed = seed,
        })
    end
    local output = project(self, attended, batch, time, width, shape)
    if active then return op("where", active, output, 0) end
    return output
end

return function(width, options)
    assert(type(options) == "table", "Attention expects heads and context options")
    for key in pairs(options) do
        assert(key == "heads" or key == "context" or key == "seed" or key == "device"
            or key == "bias" or key == "tiled_attention" or key == "causal" or key == "dtype"
            or key == "window_size" or key == "sink_tokens",
            "unknown Attention option: " .. tostring(key))
    end
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "Attention dtype must be float32 or bfloat16 or float64")
    assert(options.bias == nil or type(options.bias) == "boolean", "Attention bias must be a boolean")
    assert(options.tiled_attention == nil or type(options.tiled_attention) == "boolean",
        "Attention tiled_attention must be a boolean")
    assert(options.causal == nil or type(options.causal) == "boolean", "Attention causal must be a boolean")
    local causal = options.causal ~= false
    assert(not options.tiled_attention or causal, "Attention tiled_attention requires causal=true")
    local window_size, sink_tokens = options.window_size, options.sink_tokens
    assert(window_size == nil or (type(window_size) == "number" and window_size >= 1
        and window_size < 2^53 and window_size == math.floor(window_size)),
        "Attention window_size must be a positive exact integer")
    assert(sink_tokens == nil or (type(sink_tokens) == "number" and sink_tokens >= 0
        and sink_tokens < 2^53 and sink_tokens == math.floor(sink_tokens)),
        "Attention sink_tokens must be a non-negative exact integer")
    assert(sink_tokens == nil or window_size ~= nil, "Attention sink_tokens requires window_size")
    if window_size ~= nil then
        assert(causal, "Attention sliding window requires causal=true")
        assert(not options.tiled_attention,
            "Attention tiled_attention does not support window_size or sink_tokens")
    end
    local heads, context = options.heads, options.context
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "Attention width must be a positive integer")
    assert(type(heads) == "number" and heads >= 1 and heads % 1 == 0 and width % heads == 0,
        "Attention head count must divide its width")
    assert(type(context) == "number" and context >= 1 and context % 1 == 0, "Attention context must be a positive integer")

    local depth = width / heads
    if options.tiled_attention then
        assert(format == "float32", "tiled attention requires float32")
        assert(options.device == "cuda" and depth == 64, "tiled attention requires CUDA and head width 64")
        assert(tiled_attention.supported(), "tiled attention requires an Ampere or newer CUDA target")
    end
    local qkv = Linear(width, 3 * width, { seed = options.seed, device = options.device,
        bias = options.bias, dtype = format })
    local visibility_mask = causal_mask(qkv.weight, context, context, causal and 0 or context)
    local projection_seed = options.seed and options.seed % 2147483646 + 1
    local project = Linear(width, width, { seed = projection_seed, device = options.device,
        bias = options.bias, dtype = format })

    local layer = Module(forward):register_module("qkv", qkv):register_module("project", project)
        :register_buffer("_causal", visibility_mask, { persistent = false })
    layer._width, layer._heads, layer._depth, layer._context = width, heads, depth, context
    layer._qkv, layer._project = qkv, project
    layer._causal_flag = causal
    layer.causal = causal
    layer.window_size = window_size
    layer.sink_tokens = sink_tokens
    layer._window_size, layer._sink_tokens = window_size, sink_tokens or 0
    layer._scaled_attention = options.tiled_attention and attention.tiled or attention.causal
    return layer
end
