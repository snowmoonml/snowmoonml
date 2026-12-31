-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local matmul = require("snowmoon.backend.cuda.matmul")
local cuda = require("snowmoon.backend.cuda.device")
local softmax = require("snowmoon.backend.cuda.softmax")
local split_kv = require("snowmoon.backend.cuda.split_kv")
local cached_prefill = require("snowmoon.backend.cuda.cached_prefill")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")
local matmul_shape = require("snowmoon.ops.primitives.matmul")
local registry = require("snowmoon.ops.registry")

local attention = {}
local float32 = dtype.resolve("float32")
local bfloat16 = dtype.resolve("bfloat16")

local function long_rows(state)
    return #state.shape == 4 and state.shape[3] > 512 and state.shape[3] <= 1024 and state.count > 0
end

function attention.supported(value)
    local state = tensor.state(value)
    return state.buffer.device == "cuda" and state.buffer.dtype == "float32" and long_rows(state)
end

local function shape(inputs, divisor, queries, offset)
    local query, key, value = unpack(inputs)
    local transposed_key = { shape = { key.shape[1], key.shape[2], key.shape[4], key.shape[3] },
        strides = { key.strides[1], key.strides[2], key.strides[4], key.strides[3] },
        buffer = key.buffer, offset = key.offset }
    local product = matmul_shape({ query, transposed_key })
    local strides, count = layout.contiguous(product.shape)
    local scores = { shape = product.shape, strides = strides, offset = 0, count = count,
        buffer = { dtype = product.dtype, device = query.buffer.device } }
    local weights = scores
    if value.buffer.dtype == "bfloat16" then
        weights = { shape = scores.shape, strides = strides, offset = 0, count = count,
            buffer = { dtype = "bfloat16", device = query.buffer.device } }
    end
    local weighted = matmul_shape({ weights, value })
    return { shape = weighted.shape, dtype = "float32", key = transposed_key, product = product,
        scores = scores, weights = weights,
        weighted = weighted, divisor = divisor, queries = queries, offset = offset }
end

local function forward(output, plan, inputs)
    local scores, weights = plan.scores, plan.weights
    local release_scores, release_weights
    if weights ~= scores then
        scores.buffer.data, release_scores = cuda.allocate_scratch(scores.count, float32)
    else
        scores.buffer.data = memory.allocate(scores.count, float32, "cuda")
    end
    matmul.forward(scores, plan.product, { inputs[1], plan.key })
    if weights ~= scores then
        weights.buffer.data, release_weights = cuda.allocate_scratch(weights.count, bfloat16)
        softmax.normalize_cached_causal_scratch(scores, plan.product.columns, plan.queries, plan.offset, plan.divisor, weights)
        scores.buffer.data = nil
        release_scores()
    elseif plan.offset then
        softmax.normalize_cached_causal_scratch(scores, plan.product.columns, plan.queries, plan.offset, plan.divisor)
    else
        softmax.normalize_causal_scratch(scores, plan.product.columns, plan.divisor)
    end
    matmul.forward(output, plan.weighted, { weights, inputs[3] })
    if release_weights then
        weights.buffer.data = nil
        release_weights()
    end
end

registry.define{ name = "long_causal_attention_inference", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, divisor)
        local query, key, value = unpack(inputs)
        assert(long_rows(query) and layout.same_shape(query.shape, key.shape) and layout.same_shape(query.shape, value.shape),
            "long causal attention expects matching nonempty [batch, heads, time, depth] inputs")
        return shape(inputs, divisor)
    end,
    forward = { cuda = forward } }

registry.define{ name = "cached_causal_attention_inference", arity = 3, parameters = 4, internal = true,
    bfloat16 = true, mixed_dtypes = true,
    shape = function(inputs, divisor, queries, offset, prefill_bfloat16)
        if divisor == math.sqrt(128) and split_kv.supported(inputs[1], inputs[2], inputs[3], queries, offset) then
            return { shape = inputs[1].shape, dtype = "float32", cuda_forward = split_kv.forward }
        end
        if cached_prefill.supported(inputs[1], inputs[2], inputs[3], queries, offset) then
            local shape = inputs[1].shape
            if prefill_bfloat16 then shape = { shape[1], queries, shape[2] * (shape[3] / queries), shape[4] } end
            return { shape = shape, dtype = prefill_bfloat16 and "bfloat16" or "float32",
                cuda_forward = cached_prefill.forward,
                queries = queries, offset = offset, divisor = divisor }
        end
        return shape(inputs, divisor, queries, offset)
    end,
    forward = { cuda = function(output, plan, inputs)
        local execute = plan.cuda_forward or forward
        return execute(output, plan, inputs)
    end } }

function attention.call(query, key, value, divisor)
    return registry.call("long_causal_attention_inference", query, key, value, divisor)
end

function attention.cached(query, key, value, divisor, queries, offset, prefill_bfloat16)
    return registry.call("cached_causal_attention_inference", query, key, value, divisor, queries, offset, prefill_bfloat16)
end

return attention
