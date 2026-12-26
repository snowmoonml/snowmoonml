-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.embedding_bag")
local cuda = require("snowmoon.backend.cuda.embedding_bag")
local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, mode, zero_padding)
    local weight, ids, offsets, samples = unpack(inputs)
    assert((weight.buffer.dtype == "float32" or weight.buffer.dtype == "float64") and #weight.shape == 2
        and weight.shape[1] > 0 and weight.shape[2] > 0,
        "EmbeddingBag weight must be a nonempty float32 or float64 matrix")
    assert(#ids.shape == 1 and dtype.is_integer(ids.buffer.dtype), "EmbeddingBag expects a flat int32 or int64 ID tensor")
    assert(#offsets.shape == 1 and offsets.shape[1] > 0 and dtype.is_integer(offsets.buffer.dtype),
        "EmbeddingBag expects a nonempty flat int32 or int64 offsets tensor")
    assert(mode == "sum" or mode == "mean", "EmbeddingBag mode must be 'sum' or 'mean'")
    if samples then
        assert(mode == "sum", "EmbeddingBag per-sample weights require sum mode")
        assert(samples.buffer.dtype == weight.buffer.dtype and #samples.shape == 1
            and samples.shape[1] == ids.shape[1],
            "EmbeddingBag per-sample weights must be flat and match the weight dtype with one value per ID")
    end
    local bags, width = offsets.shape[1] - 1, weight.shape[2]
    return { shape = { bags, width }, bags = bags, classes = weight.shape[1], width = width,
        mean = mode == "mean", zero_padding = zero_padding }
end

local function layout_shape(inputs, mean, zero_padding)
    local ids, offsets = inputs[1], inputs[2]
    assert(#ids.shape == 1 and dtype.is_integer(ids.buffer.dtype),
        "EmbeddingBag expects a flat int32 or int64 ID tensor")
    assert(#offsets.shape == 1 and offsets.shape[1] > 0 and dtype.is_integer(offsets.buffer.dtype),
        "EmbeddingBag expects a nonempty flat int32 or int64 offsets tensor")
    assert(type(mean) == "boolean" and type(zero_padding) == "boolean",
        "EmbeddingBag layout flags must be booleans")
    return { shape = { ids.shape[1] }, bags = offsets.shape[1] - 1,
        mean = mean, zero_padding = zero_padding }
end

local function tokens_shape(inputs)
    local plan = layout_shape(inputs, false, false)
    plan.dtype = "int64"
    return plan
end

local function scales_shape(inputs, mean, zero_padding)
    local plan = layout_shape(inputs, mean, zero_padding)
    plan.dtype = "float32"
    return plan
end

registry.define{
    name = "embedding_bag_tokens", arity = 2, internal = true, mixed_dtypes = true, integer = true,
    jvp = false, shape = tokens_shape, forward = { cpu = cpu.layout_tokens, cuda = cuda.layout_tokens },
}

registry.define{
    name = "embedding_bag_scales", arity = 2, parameters = 2, internal = true, mixed_dtypes = true,
    integer = true, jvp = false, shape = scales_shape, forward = { cpu = cpu.layout_scales, cuda = cuda.layout_scales },
}

local function backward(gradient, node)
    local inputs = {}
    for index, value in ipairs(node.arguments) do inputs[index] = tensor.state(value) end
    local device = inputs[1].buffer.device
    local weight_grad = node.parents[1] and tensor.empty(inputs[1].shape, device, inputs[1].buffer.dtype)
    local sample_grad = node.parents[4] and tensor.empty(inputs[4].shape, device, inputs[4].buffer.dtype)
    local backend = device == "cuda" and cuda or cpu
    backend.backward(tensor.state(weight_grad), tensor.state(sample_grad), node.plan, inputs, tensor.state(gradient))
    return weight_grad, nil, nil, sample_grad
end

local function embedding_bag_higher(gradient, node)
    local weight, ids, offsets = unpack(node.arguments)
    local plan = node.plan
    local token_bags = registry.call("embedding_bag_tokens", ids, offsets)
    local token_upstream = registry.call("embedding_lookup", gradient, token_bags)
    local scales = registry.call("embedding_bag_scales", ids, offsets, plan.mean, plan.zero_padding)
    local scaled = token_upstream * scales:cast(token_upstream:dtype()):unsqueeze(2)
    return registry.call("embedding_lookup_transpose", scaled, ids, plan.classes, plan.width, plan.zero_padding),
        nil, nil
end

local function weighted_embedding_bag_higher(gradient, node)
    local weight, ids, offsets, samples = unpack(node.arguments)
    local plan = node.plan
    local token_bags = registry.call("embedding_bag_tokens", ids, offsets)
    local token_upstream = registry.call("embedding_lookup", gradient, token_bags)
    local scaled = token_upstream * samples:unsqueeze(2)
    local weight_gradient = registry.call("embedding_lookup_transpose", scaled, ids, plan.classes, plan.width,
        plan.zero_padding)
    local weight_rows = registry.call("embedding_lookup", weight, ids, plan.zero_padding)
    local sample_gradient = (token_upstream * weight_rows):sum(2)
    return weight_gradient, nil, nil, sample_gradient
end

local function embedding_bag_jvp(tangents, output, _, weight, ids, offsets, mode, zero_padding)
    if not tangents[1] then return tensor.full_like(output, 0, output:dtype()) end
    return registry.call("embedding_bag", tangents[1], ids, offsets, mode, zero_padding)
end

local function weighted_embedding_bag_jvp(tangents, output, _, weight, ids, offsets, samples, mode, zero_padding)
    local result
    if tangents[1] then
        result = registry.call("weighted_embedding_bag", tangents[1], ids, offsets, samples, mode, zero_padding)
    end
    if tangents[4] then
        local sample_part = registry.call("weighted_embedding_bag", weight, ids, offsets, tangents[4], mode, zero_padding)
        result = result and result + sample_part or sample_part
    end
    return result or tensor.full_like(output, 0, output:dtype())
end

registry.define{
    name = "embedding_bag", arity = 3, parameters = 2, internal = true, mixed_dtypes = true, float64 = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
    save_inputs = { 2, 3 }, jvp = embedding_bag_jvp, higher_order = embedding_bag_higher,
}

registry.define{
    name = "weighted_embedding_bag", arity = 4, parameters = 2, internal = true, mixed_dtypes = true, float64 = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
    jvp = weighted_embedding_bag_jvp, higher_order = weighted_embedding_bag_higher,
    save_inputs = function(parents)
        local saved = { 2, 3 }
        if parents[1] then saved[#saved + 1] = 4 end
        if parents[4] then saved[#saved + 1] = 1 end
        return saved
    end,
}

return function(weight, ids, offsets, mode, zero_padding, samples)
    if samples ~= nil then
        return registry.call("weighted_embedding_bag", weight, ids, offsets, samples, mode, zero_padding)
    end
    return registry.call("embedding_bag", weight, ids, offsets, mode, zero_padding)
end
