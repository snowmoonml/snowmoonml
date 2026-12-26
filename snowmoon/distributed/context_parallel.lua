-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local comparisons = require("snowmoon.ops.composites.comparisons")
local custom_gradient = require("snowmoon.autograd.custom_gradient").wrap
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local shape_ops = require("snowmoon.ops.composites.shape")
local tensor = require("snowmoon.core.tensor")

local op = require("snowmoon.ops.registry").call
local context_parallel, methods = {}, {}

local function contiguous(value)
    local state = tensor.state(value)
    if layout.is_contiguous(state) then return value end
    return shape_ops.contiguous(value)
end

local function shape_state(shape)
    local count = 1
    for axis = 1, #shape do count = count * shape[axis] end
    return count
end

local function gather_document_ids(self, ids)
    local state = tensor.state(ids)
    assert(state and state.buffer.device == "cuda"
        and (state.buffer.dtype == "int32" or state.buffer.dtype == "int64"),
        "context parallel document_ids must be an int32 or int64 CUDA tensor")
    local batch, local_time = state.shape[1], state.shape[2]
    if self._size == 1 then return contiguous(ids) end
    local source = contiguous(ids)
    local source_state = tensor.state(source)
    local local_count = batch * local_time
    local destination = tensor.empty({ local_count * self._size }, "cuda", source_state.buffer.dtype)
    local destination_state = tensor.state(destination)
    self._comm:all_gather(source_state.buffer.data + source_state.offset,
        destination_state.buffer.data, local_count, source_state.buffer.dtype)
    self._comm:wait()
    local strides, total = layout.contiguous({ self._size, batch, local_time })
    local blocks = tensor.alias(destination_state, { self._size, batch, local_time }, strides, 0, total)
    local ordered = shape_ops.contiguous(op("permute", blocks, { 2, 1, 3 }))
    return op("reshape", ordered, { batch, local_time * self._size })
end

local function document_block_mask(global_ids, query_start, key_start, time, format)
    local batch = tensor.state(global_ids).shape[1]
    local query = shape_ops.contiguous(global_ids:slice(2, query_start, query_start + time - 1)):reshape({ batch, time, 1 })
    local key = shape_ops.contiguous(global_ids:slice(2, key_start, key_start + time - 1)):reshape({ batch, 1, time })
    local allowed = op("mul", comparisons.eq(query, key), comparisons.ne(query, 0))
    allowed = op("cast", allowed, format)
    return op("reshape", allowed, { batch, 1, 1, time, time })
end

local function document_full_mask(global_ids, query_start, time, format)
    local state = tensor.state(global_ids)
    local batch, total = state.shape[1], state.shape[2]
    local query = shape_ops.contiguous(global_ids:slice(2, query_start, query_start + time - 1)):reshape({ batch, time, 1 })
    local key = global_ids:reshape({ batch, 1, total })
    local allowed = op("mul", comparisons.eq(query, key), comparisons.ne(query, 0))
    allowed = op("cast", allowed, format)
    return op("reshape", allowed, { batch, 1, time, total })
end

local function normalize_block_mask(mask, time)
    local shape = tensor.state(mask).shape
    if #shape == 5 then return mask end
    if #shape == 3 then return op("reshape", mask, { shape[1], 1, 1, shape[2], shape[3] }) end
    return op("reshape", mask, { 1, 1, 1, time, time })
end

local function scope_block_mask(anchor, time, query_offset, key_offset, window, sinks)
    local state = tensor.state(anchor)
    local device, format = state.buffer.device, state.buffer.dtype
    local query = op("reshape", tensor.arange(query_offset + 1, query_offset + time + 1,
        { device = device, dtype = format }), { time, 1 })
    local key = op("reshape", tensor.arange(key_offset + 1, key_offset + time + 1,
        { device = device, dtype = format }), { 1, time })
    local causal = op("cast", op("le", key, query), format)
    local window_mask = op("cast", op("le", op("add", query, 1 - window), key), format)
    local allowed = op("mul", causal, window_mask)
    if sinks > 0 then
        local sink_mask = op("cast", op("le", key, sinks), format)
        allowed = op("maximum", allowed, op("mul", causal, sink_mask))
    end
    return allowed
end

local function pack_exchange(self, values, shape, format)
    if self._size == 1 then return values end
    local count = shape_state(shape)
    local total = count * #values
    local send, receive = tensor.empty({ total }, "cuda", format), tensor.empty({ total }, "cuda", format)
    local source, target = tensor.state(send), tensor.state(receive)
    local bytes = dtype.resolve(format).bytes
    local keep = {}
    for index = 1, #values do
        local value = contiguous(values[index])
        keep[index] = value
        local state = tensor.state(value)
        assert(state and state.buffer.device == "cuda" and state.buffer.dtype == format
            and layout.same_shape(state.shape, shape),
            "context parallel collectives expect matching CUDA tensors")
        memory.copy(source.buffer.data + (index - 1) * count, "cuda",
            state.buffer.data + state.offset, "cuda", count * bytes, state)
    end
    self._comm:ring_exchange(source.buffer.data, target.buffer.data, total, format,
        (self._rank + 1) % self._size, (self._rank + self._size - 1) % self._size)
    self._comm:wait()
    local strides = layout.contiguous(shape)
    local result = {}
    for index = 1, #values do
        result[index] = tensor.alias(target, shape, strides, (index - 1) * count, count)
    end
    return result, keep, send, receive
end

local function block_attention(query, key, value, diagonal, scale, mask)
    local q = tensor.state(query)
    local k = tensor.state(key)
    local batch, heads, time, depth = unpack(q.shape)
    local kv_heads = k.shape[2]
    local groups = math.floor(heads / kv_heads)
    local query5 = op("reshape", query, { batch, kv_heads, groups, time, depth })
    local key4 = op("reshape", key, { batch, kv_heads, time, depth })
    local key5 = op("reshape", key4, { batch, kv_heads, 1, time, depth })
    local scores = op("matmul", query5, op("transpose", key5, 4, 5))
    scores = op("mul", scores, scale)
    if mask then
        local allowed = normalize_block_mask(mask, time)
        local negative = op("sub", op("mul", scores, 0), math.huge)
        scores = op("where", allowed, scores, negative)
    elseif diagonal then
        local anchor = tensor.empty({ 0 }, q.buffer.device, "float32")
        local mask_value = op("cast", causal_mask(anchor, time, time, 0), q.buffer.dtype)
        local allowed = op("reshape", mask_value, { 1, 1, 1, time, time })
        local negative = op("sub", op("mul", scores, 0), math.huge)
        scores = op("where", allowed, scores, negative)
    end
    local weights, lse
    if mask then
        local allowed = normalize_block_mask(mask, time)
        local mask_sum = op("sum", allowed, 5, true)
        local has_any = op("cast", op("lt", 0, mask_sum), q.buffer.dtype)
        local zero = op("mul", mask_sum, 0)
        local maximum = op("max", scores, 5, true)
        local safe_max = op("where", has_any, maximum, zero)
        local shifted = op("sub", scores, safe_max)
        local exponentials = op("exp", shifted)
        local total = op("sum", exponentials, 5, true)
        local one = op("add", zero, 1)
        local safe_total = op("where", has_any, total, one)
        local lse_raw = op("add", safe_max, op("log", safe_total))
        local negative_lse = op("sub", zero, math.huge)
        lse = op("where", has_any, lse_raw, negative_lse)
        local safe_lse = op("where", has_any, lse_raw, zero)
        local weights_raw = op("exp", op("sub", scores, safe_lse))
        weights = op("where", has_any, weights_raw, zero)
    else
        local maximum = op("max", scores, 5, true)
        local shifted = op("sub", scores, maximum)
        local exponentials = op("exp", shifted)
        local total = op("sum", exponentials, 5, true)
        lse = op("add", maximum, op("log", total))
        weights = op("exp", op("sub", scores, lse))
    end
    local value5 = op("reshape", value, { batch, kv_heads, 1, time, depth })
    local output = op("matmul", weights, value5)
    output = op("reshape", output, { batch, heads, time, depth })
    lse = op("reshape", lse, { batch, heads, time, 1 })
    return output, lse
end

local function merge_online(output, lse, next_output, next_lse)
    local maximum = op("where", op("lt", lse, next_lse), next_lse, lse)
    local zero = op("sum", op("mul", output, 0), 4, true)
    local neg_inf = op("sub", zero, math.huge)
    local finite = op("lt", neg_inf, maximum)
    local left = op("where", finite, op("exp", op("sub", lse, maximum)), 0)
    local right = op("where", finite, op("exp", op("sub", next_lse, maximum)), 0)
    local total = op("add", left, right)
    local safe_total = op("where", finite, total, 1)
    local merged = op("div", op("add", op("mul", output, left), op("mul", next_output, right)), safe_total)
    local merged_lse = op("add", maximum, op("log", safe_total))
    return merged, merged_lse
end

local function ring_forward(self, query, key, value, causal, scale, window, sinks, global_ids)
    local rank, size = self._rank, self._size
    local time = tensor.state(query).shape[3]
    local format = tensor.state(query).buffer.dtype
    local use_scope = window ~= nil
    local function mask_for(block)
        if not use_scope and not global_ids then return nil end
        local mask
        if use_scope then mask = scope_block_mask(query, time, rank * time, block * time, window, sinks) end
        if global_ids then
            local documents = document_block_mask(global_ids, rank * time + 1, block * time + 1, time, format)
            if mask then
                mask = op("mul", op("reshape", mask, { 1, 1, 1, time, time }), documents)
            elseif causal and block == rank then
                local diagonal = op("cast", causal_mask(query, time, time, 0), format)
                mask = op("mul", documents, op("reshape", diagonal, { 1, 1, 1, time, time }))
            else
                mask = documents
            end
        end
        return mask
    end
    local current_key, current_value = key, value
    local output, lse = block_attention(query, current_key, current_value, causal and not use_scope,
        scale, mask_for(rank))
    for step = 1, size - 1 do
        local received, keep = pack_exchange(self, { current_key, current_value }, tensor.state(key).shape,
            tensor.state(key).buffer.dtype)
        current_key, current_value = received[1], received[2]
        local block = (rank - step) % size
        if (not causal) or block <= rank then
            local next_output, next_lse = block_attention(query, current_key, current_value, false,
                scale, mask_for(block))
            output, lse = merge_online(output, lse, next_output, next_lse)
        end
        keep = nil
    end
    return output, lse
end

local function ring_backward(self, saved, gradient, causal, scale, window, sinks, global_ids)
    local query, key, value, output, lse = saved.q, saved.k, saved.v, saved.out, saved.lse
    local grad = contiguous(gradient)
    local q = tensor.state(query)
    local k = tensor.state(key)
    local batch, heads, time, depth = unpack(q.shape)
    local kv_heads = k.shape[2]
    local groups = math.floor(heads / kv_heads)
    local rank, size = self._rank, self._size
    local format = q.buffer.dtype
    local use_scope = window ~= nil
    local function mask_for(block)
        if not use_scope and not global_ids then return nil end
        local mask
        if use_scope then mask = scope_block_mask(query, time, rank * time, block * time, window, sinks) end
        if global_ids then
            local documents = document_block_mask(global_ids, rank * time + 1, block * time + 1, time, format)
            if mask then
                mask = op("mul", op("reshape", mask, { 1, 1, 1, time, time }), documents)
            elseif causal and block == rank then
                local diagonal = op("cast", causal_mask(query, time, time, 0), format)
                mask = op("mul", documents, op("reshape", diagonal, { 1, 1, 1, time, time }))
            else
                mask = documents
            end
        end
        return mask
    end
    local delta = op("sum", op("mul", grad, output), 4, true)
    local query_gradient = op("mul", query, 0)
    local current_key, current_value = key, value
    local key_gradient, value_gradient = op("mul", key, 0), op("mul", value, 0)
    for step = 0, size - 1 do
        local block = (rank - step) % size
        if (not causal) or block <= rank then
            local diagonal = causal and not use_scope and block == rank
            local query5 = op("reshape", query, { batch, kv_heads, groups, time, depth })
            local key5 = op("reshape", current_key, { batch, kv_heads, 1, time, depth })
            local value5 = op("reshape", current_value, { batch, kv_heads, 1, time, depth })
            local scores = op("mul", op("matmul", query5, op("transpose", key5, 4, 5)), scale)
            local block_mask = mask_for(block)
            local allowed
            if block_mask then
                allowed = normalize_block_mask(block_mask, time)
                local negative = op("sub", op("mul", scores, 0), math.huge)
                scores = op("where", allowed, scores, negative)
            elseif diagonal then
                local anchor = tensor.empty({ 0 }, q.buffer.device, "float32")
                local mask_value = op("cast", causal_mask(anchor, time, time, 0), q.buffer.dtype)
                allowed = op("reshape", mask_value, { 1, 1, 1, time, time })
                local negative = op("sub", op("mul", scores, 0), math.huge)
                scores = op("where", allowed, scores, negative)
            end
            local lse5 = op("reshape", lse, { batch, kv_heads, groups, time, 1 })
            local weights
            if block_mask then
                local mask_sum = op("sum", allowed, 5, true)
                local has_any = op("lt", 0, mask_sum)
                local zero = op("mul", mask_sum, 0)
                local safe_lse = op("where", has_any, lse5, zero)
                weights = op("where", has_any, op("exp", op("sub", scores, safe_lse)), zero)
            else
                weights = op("exp", op("sub", scores, lse5))
            end
            local grad5 = op("reshape", grad, { batch, kv_heads, groups, time, depth })
            local value_part = op("sum", op("matmul", op("transpose", weights, 4, 5), grad5), 3, false)
            value_gradient = op("add", value_gradient, value_part)
            local probability_gradient = op("matmul", grad5, op("transpose", value5, 4, 5))
            local delta5 = op("reshape", delta, { batch, kv_heads, groups, time, 1 })
            local score_gradient = op("mul", weights, op("sub", probability_gradient, delta5))
            if scale ~= 1 then score_gradient = op("mul", score_gradient, scale) end
            local query_part = op("matmul", score_gradient, key5)
            query_gradient = op("add", query_gradient,
                op("reshape", query_part, { batch, heads, time, depth }))
            local key_part = op("sum", op("matmul", op("transpose", score_gradient, 4, 5), query5), 3, false)
            key_gradient = op("add", key_gradient, key_part)
        end
        if size > 1 then
            local received = pack_exchange(self, { current_key, current_value, key_gradient, value_gradient },
                k.shape, format)
            current_key, current_value = received[1], received[2]
            key_gradient, value_gradient = received[3], received[4]
        end
    end
    return query_gradient, key_gradient, value_gradient
end

local function gather_time(self, value)
    local shape = tensor.state(value).shape
    local format = tensor.state(value).buffer.dtype
    local local_count = shape_state(shape)
    local function forward(input)
        local source = contiguous(input)
        local source_state = tensor.state(source)
        local destination = tensor.empty({ self._size * local_count }, "cuda", format)
        local destination_state = tensor.state(destination)
        self._comm:all_gather(source_state.buffer.data + source_state.offset,
            destination_state.buffer.data, local_count, format)
        self._comm:wait()
        local flat_shape = { self._size, shape[1], shape[2], shape[3], shape[4] }
        local strides, total = layout.contiguous(flat_shape)
        local blocks = tensor.alias(destination_state, flat_shape, strides, 0, total)
        local ordered = shape_ops.contiguous(op("permute", blocks, { 2, 3, 1, 4, 5 }))
        return op("reshape", ordered, { shape[1], shape[2], shape[3] * self._size, shape[4] })
    end
    local function backward(_, gradient)
        local full = shape_ops.contiguous(gradient)
        local reshaped = op("reshape", full, { shape[1], shape[2], self._size, shape[3], shape[4] })
        local ordered = shape_ops.contiguous(op("permute", reshaped, { 3, 1, 2, 4, 5 }))
        local ordered_state = tensor.state(ordered)
        local result = tensor.empty(shape, "cuda", format)
        local result_state = tensor.state(result)
        self._comm:reduce_scatter_sum(ordered_state.buffer.data + ordered_state.offset,
            result_state.buffer.data, local_count, format)
        self._comm:wait()
        return result
    end
    return custom_gradient(forward, backward)(value)
end

local function all_gather_attention(self, query, key, value, causal, scale, explicit_scale, window, sinks,
    global_ids)
    local attention = require("snowmoon.nn.scaled_dot_product_attention")
    local full_key = gather_time(self, key)
    local full_value = gather_time(self, value)
    local config = { causal = causal }
    if explicit_scale then config.scale = scale end
    if window ~= nil then config.window_size, config.sink_tokens = window, sinks or 0 end
    if causal then config.query_offset = self._rank * tensor.state(query).shape[3] end
    if global_ids then
        local time = tensor.state(query).shape[3]
        local format = tensor.state(query).buffer.dtype
        local allowed = document_full_mask(global_ids, self._rank * time + 1, time, format)
        config.attention_mask = op("sub", 1, allowed)
    end
    return attention.run(query, full_key, full_value, config)
end

local function validate_attention(self, query, key, value, options)
    assert(type(options) == "table" or options == nil, "context parallel attention options must be a table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "causal" or name == "scale" or name == "window_size" or name == "sink_tokens"
            or name == "document_ids", "unknown context parallel attention option: " .. tostring(name))
    end
    assert(options.causal == nil or type(options.causal) == "boolean",
        "context parallel attention causal must be a boolean")
    assert(options.scale == nil or (type(options.scale) == "number" and math.abs(options.scale) < math.huge),
        "context parallel attention scale must be finite")
    local window, sinks = options.window_size, options.sink_tokens
    assert(window == nil or (type(window) == "number" and window >= 1 and window < 2^53
        and window == math.floor(window)), "context parallel attention window_size must be a positive exact integer")
    assert(sinks == nil or (type(sinks) == "number" and sinks >= 0 and sinks < 2^53
        and sinks == math.floor(sinks)), "context parallel attention sink_tokens must be a non-negative exact integer")
    if window ~= nil then
        assert(options.causal ~= false, "attention sliding window requires causal=true")
    end
    assert(sinks == nil or window ~= nil, "attention sink_tokens requires window_size")
    local q, k, v = tensor.state(query), tensor.state(key), tensor.state(value)
    assert(q and k and v, "context parallel attention expects tensors")
    local message = "context parallel attention expects nonempty [batch, heads, time, depth] query tensor"
    assert(#q.shape == 4 and q.count > 0 and q.shape[1] > 0 and q.shape[2] > 0 and q.shape[3] > 0
        and q.shape[4] > 0, message)
    assert(k and v and layout.same_shape(k.shape, v.shape), "context parallel key and value shapes must match")
    local batch, heads, time, depth = unpack(q.shape)
    assert(#k.shape == 4 and k.shape[1] == batch and k.shape[3] == time and k.shape[4] == depth
        and k.shape[2] > 0 and heads % k.shape[2] == 0,
        "context parallel attention has incompatible query, key and value shapes")
    assert(q.buffer.device == "cuda" and k.buffer.device == "cuda" and v.buffer.device == "cuda",
        "context parallel attention requires CUDA tensors")
    assert(q.buffer.device == k.buffer.device and q.buffer.device == v.buffer.device,
        "context parallel attention tensors must share a device")
    local format = q.buffer.dtype
    assert(k.buffer.dtype == format and v.buffer.dtype == format,
        "context parallel attention tensors must share a dtype")
    if self._mode == "all_gather" then
        assert(format == "float32", "all_gather context parallel attention supports float32 tensors")
    else
        assert(format == "float32" or format == "float64",
            "ring context parallel attention supports float32 and float64 tensors")
    end
    local document_ids = options.document_ids
    if document_ids ~= nil then
        local document_state = tensor.state(document_ids)
        assert(document_state and (document_state.buffer.dtype == "int32" or document_state.buffer.dtype == "int64")
            and document_state.buffer.device == "cuda",
            "context parallel document_ids must be an int32 or int64 CUDA tensor")
        assert(#document_state.shape == 2 and document_state.shape[1] == batch
            and document_state.shape[2] == time,
            "context parallel document_ids must match query batch and local time")
        local host = document_ids:cast("int64"):to("cpu"):to_table({ flat = true })
        for _, raw in ipairs(host) do
            local value = tonumber(raw)
            assert(value ~= nil and value >= 0 and value < 2^53 and value % 1 == 0,
                "context parallel document_ids must contain non-negative exact integers")
        end
    end
    local causal = options.causal ~= false
    local scale = options.scale or 1 / math.sqrt(depth)
    return causal, scale, options.scale ~= nil, window, sinks, document_ids
end

function context_parallel.new(state, options)
    capture.require_eager("creating a context parallel group")
    assert(type(state) == "table" and state.comm and state.comm.handle, "distributed group is closed or invalid")
    assert(options == nil or type(options) == "table", "context parallel options must be a table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mode", "unknown context parallel option: " .. tostring(name))
    end
    local mode = options.mode or "ring"
    assert(mode == "ring" or mode == "all_gather", "context parallel mode must be 'ring' or 'all_gather'")
    assert(type(state.rank) == "number" and type(state.size) == "number" and state.size >= 1,
        "invalid distributed context parallel state")
    return setmetatable({ _comm = state.comm, _rank = state.rank, _size = state.size, _mode = mode },
        { __index = methods })
end

function methods:rank()
    capture.require_eager("reading context parallel rank")
    return self._rank
end

function methods:size()
    capture.require_eager("reading context parallel size")
    return self._size
end

function methods:attention(query, key, value, options)
    capture.require_eager("context parallel attention")
    replay.reject("context parallel attention")
    local causal, scale, explicit_scale, window, sinks, document_ids = validate_attention(self, query, key, value, options)
    local global_ids = document_ids and gather_document_ids(self, document_ids) or nil
    if self._mode == "all_gather" then
        return all_gather_attention(self, query, key, value, causal, scale, explicit_scale, window, sinks, global_ids)
    end
    local forward = function(query_value, key_value, value_value)
        local q, k, v = contiguous(query_value), contiguous(key_value), contiguous(value_value)
        local output, lse = ring_forward(self, q, k, v, causal, scale, window, sinks, global_ids)
        return output, { q = q, k = k, v = v, out = output, lse = lse }
    end
    local backward = function(saved, gradient)
        local dq, dk, dv = ring_backward(self, saved, gradient, causal, scale, window, sinks, global_ids)
        return dq, dk, dv
    end
    return custom_gradient(forward, backward)(query, key, value)
end

return context_parallel
