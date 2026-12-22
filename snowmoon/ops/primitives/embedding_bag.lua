-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.embedding_bag")
local cuda = require("snowmoon.backend.cuda.embedding_bag")
local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, mode, zero_padding)
    local weight, ids, offsets, samples = unpack(inputs)
    assert(weight.buffer.dtype == "float32" and #weight.shape == 2
        and weight.shape[1] > 0 and weight.shape[2] > 0, "EmbeddingBag weight must be a nonempty float32 matrix")
    assert(#ids.shape == 1 and dtype.is_integer(ids.buffer.dtype), "EmbeddingBag expects a flat int32 or int64 ID tensor")
    assert(#offsets.shape == 1 and offsets.shape[1] > 0 and dtype.is_integer(offsets.buffer.dtype),
        "EmbeddingBag expects a nonempty flat int32 or int64 offsets tensor")
    assert(mode == "sum" or mode == "mean", "EmbeddingBag mode must be 'sum' or 'mean'")
    if samples then
        assert(mode == "sum", "EmbeddingBag per-sample weights require sum mode")
        assert(samples.buffer.dtype == "float32" and #samples.shape == 1 and samples.shape[1] == ids.shape[1],
            "EmbeddingBag per-sample weights must be flat float32 with one value per ID")
    end
    local bags, width = offsets.shape[1] - 1, weight.shape[2]
    return { shape = { bags, width }, bags = bags, classes = weight.shape[1], width = width,
        mean = mode == "mean", zero_padding = zero_padding }
end

local function backward(gradient, node)
    local inputs = {}
    for index, value in ipairs(node.arguments) do inputs[index] = tensor.state(value) end
    local device = inputs[1].buffer.device
    local weight_grad = node.parents[1] and tensor.empty(inputs[1].shape, device, "float32")
    local sample_grad = node.parents[4] and tensor.empty(inputs[4].shape, device, "float32")
    local backend = device == "cuda" and cuda or cpu
    backend.backward(tensor.state(weight_grad), tensor.state(sample_grad), node.plan, inputs, tensor.state(gradient))
    return weight_grad, nil, nil, sample_grad
end

registry.define{
    name = "embedding_bag", arity = 3, parameters = 2, internal = true, mixed_dtypes = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
    save_inputs = { 2, 3 },
}

registry.define{
    name = "weighted_embedding_bag", arity = 4, parameters = 2, internal = true, mixed_dtypes = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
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
