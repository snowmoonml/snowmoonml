-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local triplet = {}

local function inputs(anchor, positive, negative, name)
    local first = assert(tensor.state(anchor), name .. " expects anchor, positive, and negative tensors")
    local second = assert(tensor.state(positive), name .. " expects anchor, positive, and negative tensors")
    local third = assert(tensor.state(negative), name .. " expects anchor, positive, and negative tensors")
    for _, current in ipairs({ first, second, third }) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "bfloat16", name .. " expects float32 or bfloat16 tensors")
        assert(current.buffer.device == first.buffer.device, "tensor devices must match")
        assert(layout.same_shape(first.shape, current.shape), name .. " requires matching shapes")
    end
    assert(#first.shape >= 2, name .. " expects at least two dimensions")
    local function wide(value, current)
        return current.buffer.dtype == "bfloat16" and value:cast("float32") or value
    end
    return wide(anchor, first), wide(positive, second), wide(negative, third)
end

local function distance(left, right, p, axis, epsilon)
    local difference = left - right
    if p == math.huge then
        return difference:abs():max(axis, false) + epsilon
    end
    local magnitude = difference:abs()
    local powered = p == 1 and magnitude or (magnitude * magnitude)
    local total = powered:sum(axis, false) + epsilon
    if p == 1 then return total end
    return total:sqrt()
end

function triplet.triplet_margin_loss(anchor, positive, negative, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected triplet margin loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin" or key == "p" or key == "epsilon",
            "unknown triplet margin loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "triplet margin loss")
    local margin = options.margin == nil and 1 or options.margin
    assert(type(margin) == "number", "TripletMarginLoss margin must be a non-negative finite FP32 value")
    margin = dtype.scalar(margin)
    assert(margin >= 0 and margin < math.huge,
        "TripletMarginLoss margin must be a non-negative finite FP32 value")
    local p = options.p == nil and 2 or options.p
    assert(p == 1 or p == 2 or p == math.huge, "TripletMarginLoss p must be 1, 2, or math.huge")
    local epsilon = options.epsilon == nil and 1e-6 or options.epsilon
    assert(type(epsilon) == "number", "TripletMarginLoss epsilon must be a positive finite FP32 value")
    epsilon = dtype.scalar(epsilon)
    assert(epsilon > 0 and epsilon < math.huge,
        "TripletMarginLoss epsilon must be a positive finite FP32 value")
    local a, positive_tensor, negative_tensor = inputs(anchor, positive, negative, "triplet margin loss")
    local rank = #a:shape()
    local positive_distance = distance(a, positive_tensor, p, rank, epsilon)
    local negative_distance = distance(a, negative_tensor, p, rank, epsilon)
    local raw = margin + positive_distance - negative_distance
    local values = op("where", raw:gt(0), raw, 0)
    return loss.reduce(values, reduction)
end

function triplet.TripletMarginLoss(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "TripletMarginLoss options must be a table")
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    local layer = Module(function(_, anchor, positive, negative)
        return triplet.triplet_margin_loss(anchor, positive, negative, copy)
    end)
    layer.options = copy
    return layer
end

return triplet
