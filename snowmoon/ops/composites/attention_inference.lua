-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local matmul = require("snowmoon.backend.cuda.matmul")
local softmax = require("snowmoon.backend.cuda.softmax")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")
local matmul_shape = require("snowmoon.ops.primitives.matmul")
local registry = require("snowmoon.ops.registry")

local attention = {}
local float32 = dtype.resolve("float32")

local function long_rows(state)
    return #state.shape == 4 and state.shape[3] > 512 and state.shape[3] <= 1024 and state.count > 0
end

function attention.supported(value)
    local state = tensor.state(value)
    return state.buffer.device == "cuda" and state.buffer.dtype == "float32" and long_rows(state)
end

local function shape(inputs, divisor)
    local query, key, value = unpack(inputs)
    assert(long_rows(query) and layout.same_shape(query.shape, key.shape) and layout.same_shape(query.shape, value.shape),
        "long causal attention expects matching nonempty [batch, heads, time, depth] inputs")
    local transposed_key = { shape = { key.shape[1], key.shape[2], key.shape[4], key.shape[3] },
        strides = { key.strides[1], key.strides[2], key.strides[4], key.strides[3] },
        buffer = key.buffer, offset = key.offset }
    local product = matmul_shape({ query, transposed_key })
    local strides, count = layout.contiguous(product.shape)
    local scores = { shape = product.shape, strides = strides, offset = 0, count = count,
        buffer = { dtype = product.dtype, device = query.buffer.device } }
    return { shape = query.shape, key = transposed_key, product = product, scores = scores,
        weighted = matmul_shape({ scores, value }), divisor = divisor }
end

local function forward(output, plan, inputs)
    local scores = plan.scores
    scores.buffer.data = memory.allocate(scores.count, float32, "cuda")
    matmul.forward(scores, plan.product, { inputs[1], plan.key })
    softmax.normalize_causal_scratch(scores, plan.product.columns, plan.divisor)
    matmul.forward(output, plan.weighted, { scores, inputs[3] })
end

registry.define{ name = "long_causal_attention_inference", arity = 3, parameters = 1, internal = true,
    shape = shape, forward = { cuda = forward } }

function attention.call(query, key, value, divisor)
    return registry.call("long_causal_attention_inference", query, key, value, divisor)
end

return attention
