-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local inference = require("snowmoon.ops.composites.attention_inference")
local scope_mask = require("snowmoon.ops.composites.attention_scope")
local position_mask = require("snowmoon.ops.composites.attention_position_mask")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local causal_softmax = require("snowmoon.ops.composites.causal_softmax")
local apply_dropout = require("snowmoon.ops.composites.dropout")
local softmax = require("snowmoon.nn.softmax").softmax
local tiled_attention = require("snowmoon.ops.composites.tiled_attention")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local kv_cache = require("snowmoon.nn.kv_cache")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local remat = require("snowmoon.autograd.remat")
local remat_policy = require("snowmoon.autograd.remat_policy")
local op = registry.call
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")

local attention = {}

local function packed(value, shape)
    local state = tensor.state(value)
    if not layout.is_contiguous(state) then value = value:to(state.buffer.device) end
    return value:reshape(shape)
end

function attention.causal(query, key, value, causal, divisor, dropout, seed, scale)
    if scale == nil and dropout == nil and not capture.current() and not tape.recording()
        and not registry.forward_active() and inference.supported(query)
        and layout.same_shape(query:shape(), value:shape()) then
        return inference.call(query, key, value, divisor)
    end
    local scores = query:matmul(key:transpose(3, 4))
    if scale ~= nil then
        scores = scores * scale
        divisor = 1
    end
    local weights
    if type(dropout) == "number" then
        weights = causal_softmax(scores, divisor, causal, dropout, seed)
    else
        weights = causal_softmax(scores, divisor, causal)
        if dropout then weights = dropout(weights) end
    end
    return weights:matmul(value)
end

function attention.tiled(query, key, value, causal, divisor, dropout, seed)
    if not capture.current() and tape.recording() and not registry.higher_order()
        and (dropout == nil or type(dropout) == "number") then
        return tiled_attention.call(query, key, value, divisor, dropout, seed, true, true)
    end
    return attention.causal(query, key, value, causal, divisor, dropout, seed)
end

local function intersect(left, right)
    return left and left * right or right
end

function attention.apply(query, key, value, plan)
    local group_shape = plan.group_shape
    local rank = group_shape and 5 or 4
    local scores = query:matmul(key:transpose(rank - 1, rank))
    if group_shape then scores = scores:reshape(plan.score_shape) end
    scores = plan.scale and scores * plan.scale or scores / plan.divisor
    local allowed, rows = plan.allowed, plan.rows
    if plan.bias then
        scores = scores + plan.bias
        allowed = intersect(allowed, plan.bias:eq(-math.huge):eq(0))
    end

    local weights
    if allowed then
        local selected = op("where", allowed, scores, -math.huge)
        if plan.nonempty_causal_rows then
            weights = softmax(selected, 4)
        else
            rows = rows or op("lt", 0, allowed:sum(4, true))
            -- Keep softmax well-defined and its gradient zero on fully blocked rows.
            weights = op("where", rows, softmax(op("where", rows, selected, 0), 4), 0)
        end
    else
        weights = softmax(scores, 4)
    end
    if type(plan.dropout) == "number" then
        weights = apply_dropout(weights, plan.dropout, plan.seed)
    elseif plan.dropout then
        weights = op("where", rows, op("where", allowed, plan.dropout(weights), 0), 0)
    end
    if group_shape then weights = weights:reshape(group_shape) end
    local output = weights:matmul(value)
    if group_shape then output = output:reshape(plan.output_shape) end
    return rows and op("where", rows, output, 0) or output
end

local function state(value, name)
    local input = tensor.state(value)
    assert(input and #input.shape == 4 and input.count > 0,
        "scaled_dot_product_attention " .. name .. " must be a nonempty [batch, heads, time, depth] tensor")
    return input
end

local function validate_options(options)
    assert(options == nil or type(options) == "table", "expected scaled_dot_product_attention options table")
    options = options or {}
    for field in pairs(options) do
        assert(field == "causal" or field == "query_offset" or field == "attention_mask" or field == "bias"
            or field == "scale" or field == "dropout" or field == "seed" or field == "cache"
            or field == "window_size" or field == "sink_tokens",
            "unknown scaled_dot_product_attention option: " .. tostring(field))
    end
    assert(options.causal == nil or type(options.causal) == "boolean", "attention causal must be a boolean")
    local window, sinks = options.window_size, options.sink_tokens
    assert(window == nil or (type(window) == "number" and window >= 1 and window < 2^53
        and window == math.floor(window)), "attention window_size must be a positive exact integer")
    assert(sinks == nil or (type(sinks) == "number" and sinks >= 0 and sinks < 2^53
        and sinks == math.floor(sinks)), "attention sink_tokens must be a non-negative exact integer")
    if window ~= nil then
        local causal_enabled = options.causal == true
            or (options.cache ~= nil and options.causal ~= false)
        assert(causal_enabled, "attention sliding window requires causal=true")
    end
    assert(sinks == nil or window ~= nil, "attention sink_tokens requires window_size")
    local offset, scale, probability, seed = options.query_offset, options.scale, options.dropout, options.seed
    assert(offset == nil or (options.causal and type(offset) == "number" and math.abs(offset) < 2^53
        and offset % 1 == 0), "attention query_offset requires causal=true and an exact integer")
    assert(scale == nil or (type(scale) == "number" and math.abs(dtype.scalar(scale)) < math.huge),
        "attention scale must be finite in float32")
    assert(probability == nil or (type(probability) == "number" and probability >= 0 and probability < 1),
        "attention dropout probability must be in [0, 1)")
    assert((seed == nil and (probability == nil or probability == 0))
        or (type(seed) == "number" and seed >= 0 and seed < 2^32 and seed % 1 == 0),
        "attention dropout seed must be an unsigned 32-bit integer")
    if options.cache ~= nil then
        assert(options.causal ~= false and offset == nil and (probability == nil or probability == 0) and seed == nil,
            "KV cache attention requires causal attention with an automatic offset and no dropout")
    end
    return options
end

local function score_operand(value, shape, device, name, format)
    if value == nil then return nil end
    local input = tensor.state(value)
    local expected = format == "bfloat16" and "float32" or format
    local label = expected == "float64" and "FP64" or "FP32"
    assert(input and input.buffer.device == device and input.buffer.dtype == expected,
        "attention " .. name .. " must be an " .. label .. " tensor on the input device")
    local dims = input.shape
    local canonical = dims
    if #dims == 2 then canonical = { 1, 1, dims[1], dims[2] }
    elseif #dims == 3 then canonical = { dims[1], 1, dims[2], dims[3] } end
    local message = "attention " .. name .. " must broadcast to [batch, query_heads, query_time, key_time]"
    assert(#canonical == 4, message)
    for axis, extent in ipairs(canonical) do assert(extent == 1 or extent == shape[axis], message) end
    return dims == canonical and value or packed(value, canonical)
end

local function run(query, key, value, config, cache_offset, key_positions)
    local q, k, v = state(query, "query"), state(key, "key"), state(value, "value")
    local batch, heads, queries, depth = unpack(q.shape)
    local _, kv_heads, keys = unpack(k.shape)
    local value_depth = v.shape[4]
    assert(batch == k.shape[1] and batch == v.shape[1] and depth == k.shape[4]
        and kv_heads == v.shape[2] and keys == v.shape[3],
        "scaled_dot_product_attention has incompatible Q, K and V shapes")
    assert(heads % kv_heads == 0, "attention query heads must be a multiple of key/value heads")
    local device, format = q.buffer.device, q.buffer.dtype
    assert(device == k.buffer.device and device == v.buffer.device, "attention tensors must share a device")
    assert((format == "float32" or format == "float64" or format == "bfloat16")
        and k.buffer.dtype == format and v.buffer.dtype == format,
        "attention expects matching float32, float64, or bfloat16 Q, K and V")
    local causal = config.causal or cache_offset ~= nil
    assert(not causal or queries == keys or config.query_offset ~= nil or cache_offset ~= nil,
        "causal attention with different query and key lengths requires query_offset")

    local score_shape = { batch, heads, queries, keys }
    local mask = score_operand(config.attention_mask, score_shape, device, "attention_mask", format)
    local bias = score_operand(config.bias, score_shape, device, "bias", format)
    local divisor = math.sqrt(depth)
    local dropout = config.dropout and config.dropout > 0 and config.dropout or nil
    local offset = cache_offset or config.query_offset or 0
    local scoped = config.window_size ~= nil
    local dense_cache = cache_offset ~= nil and offset >= 0
        and not mask and not bias and not scoped and key_positions == nil
    local fast_precision = (format == "float32" and precision.get("matmul") == "float32")
        or (format == "bfloat16" and precision.get("matmul") == "bfloat16")
    if dense_cache and device == "cuda" and fast_precision and config.scale == nil
        and not capture.current() and not replay.current() and not tape.recording()
        and not registry.forward_active() and not precision.is_deterministic()
        and precision.get("activations") == "float32" and precision.get("autocast") == "float32" then
        if heads == kv_heads then return inference.cached(query, key, value, divisor, queries, offset) end
        -- A KV head can serve all its queries in one matrix product.
        local grouped = packed(query, { batch, kv_heads, (heads / kv_heads) * queries, depth })
        local result = inference.cached(grouped, key, value, divisor, queries, offset, config.prefill_bfloat16)
        if config.prefill_bfloat16 and result:dtype() == "bfloat16" then return result:transpose(2, 3) end
        return result:reshape({ batch, heads, queries, value_depth })
    end
    if causal and queries == keys and offset == 0 and heads == kv_heads
        and format == "float32" and not mask and not bias and not scoped and key_positions == nil then
        local causal_divisor, causal_scale = divisor, nil
        if config.scale ~= nil then
            if config.scale == 1 then
                causal_divisor = 1
            else
                causal_scale = config.scale
            end
        end
        return attention.causal(query, key, value, nil, causal_divisor, dropout, config.seed, causal_scale)
    end
    if causal and queries == 1 and offset >= keys - 1 and heads == kv_heads
        and format == "float32" and not mask and not bias and dropout == nil and not scoped
        and key_positions == nil then
        -- A single query past the end of all keys attends to every key; avoid
        -- materializing an all-visible causal mask and row-mask `where` chain.
        local scores = query:matmul(key:transpose(3, 4))
        if config.scale == nil then
            scores = scores / divisor
        elseif config.scale ~= 1 then
            scores = scores * config.scale
        end
        return softmax(scores, 4):matmul(value)
    end
    local function score_mask(value)
        if format == "float64" then return op("cast", value, "float64") end
        return value
    end
    local allowed = mask and mask:eq(0)
    if key_positions ~= nil then
        local reflected = position_mask(key_positions, queries, offset, config.window_size,
            config.sink_tokens or 0):reshape({ 1, 1, queries, keys })
        allowed = intersect(allowed, score_mask(reflected))
    elseif scoped then
        local reflected = scope_mask(query, queries, keys, offset, config.window_size,
            config.sink_tokens or 0):reshape({ 1, 1, queries, keys })
        allowed = intersect(allowed, score_mask(reflected))
    elseif causal and offset < keys - 1 then
        allowed = intersect(allowed,
            score_mask(causal_mask(query, queries, keys, offset):reshape({ 1, 1, queries, keys })))
    end
    if allowed ~= nil then allowed = score_mask(allowed) end
    if format == "bfloat16" then value = value:cast("float32") end
    local plan = { divisor = divisor, scale = config.scale, dropout = dropout, seed = config.seed,
        allowed = allowed, bias = bias, score_shape = score_shape }
    -- An unmasked dense cache always exposes its first key to every query.
    plan.nonempty_causal_rows = dense_cache
    if heads ~= kv_heads then
        local group = heads / kv_heads
        query = packed(query, { batch, kv_heads, group, queries, depth })
        key = op("stack_axis", key, 3)
        value = op("stack_axis", value, 3)
        plan.group_shape = { batch, kv_heads, group, queries, keys }
        plan.output_shape = { batch, heads, queries, value_depth }
    end
    return attention.apply(query, key, value, plan)
end

local function run_cached(query, key, value, config, project)
    assert(state(query, "query").shape[3] == state(key, "key").shape[3],
        "query and key chunk lengths must match with a KV cache")
    local cache_window = config.cache:window_size()
    if cache_window ~= nil then
        assert(config.window_size ~= nil, "compact KV cache requires attention window_size")
        assert(config.window_size <= cache_window, "attention window_size exceeds compact KV cache retention")
        assert((config.sink_tokens or 0) <= config.cache:sink_tokens(),
            "attention sink_tokens exceeds compact KV cache retention")
    end
    return kv_cache.with_append(config.cache, key, value, function(all_keys, all_values, offset, key_positions)
        local output = run(query, all_keys, all_values, config, offset, key_positions)
        return project and project(output) or output
    end)
end

local function storage_cast(input, output)
    local state = tensor.state(input)
    if not state or not tensor.state(output) then return output end
    local storage = precision.activation_storage(state.buffer.device, state.buffer.dtype,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function wide(query, compute)
    local input = tensor.state(query)
    if input and input.buffer.device == "cuda" and input.buffer.dtype == "float32"
        and precision.get("activations") ~= "float32" then
        local modes = precision.modes()
        modes.autocast, modes.activations = "float32", "float32"
        return precision.restore_modes(modes, compute)
    end
    return compute()
end

local function execute(query, key, value, config)
    local output = wide(query, function()
        if config.cache ~= nil then return run_cached(query, key, value, config) end
        return run(query, key, value, config)
    end)
    return storage_cast(query, output)
end

function attention.run(query, key, value, options)
    local config = validate_options(options)
    if config.cache == nil and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() and tape.recording() then
        local q, k = state(query, "query"), state(key, "key")
        local count = q.shape[1] * q.shape[2] * q.shape[3] * k.shape[3]
        local bytes = count < 2^53 and count * dtype.resolve(q.buffer.dtype).bytes or 2^53 - 1
        if remat_policy.select("attention", bytes) then
            local mask, bias = config.attention_mask, config.bias
            local mask_argument = mask or query
            local bias_argument = bias or key
            local plain = {}
            for name, value_option in pairs(config) do
                if name ~= "attention_mask" and name ~= "bias" then plain[name] = value_option end
            end
            local has_mask, has_bias = mask ~= nil, bias ~= nil
            local wrapped = remat.wrap(function(query_value, key_value, value_value, mask_value, bias_value)
                local inner = {}
                for name, value_option in pairs(plain) do inner[name] = value_option end
                if has_mask then inner.attention_mask = mask_value end
                if has_bias then inner.bias = bias_value end
                return storage_cast(query_value, wide(query_value, function()
                    return run(query_value, key_value, value_value, inner)
                end))
            end)
            return wrapped(query, key, value, mask_argument, bias_argument)
        end
    end
    return execute(query, key, value, config)
end

function attention.cached(query, key, value, cache, project, prefill_bfloat16)
    return storage_cast(query, wide(query, function()
        return run_cached(query, key, value, { cache = cache, prefill_bfloat16 = prefill_bfloat16 }, project)
    end))
end

return attention
