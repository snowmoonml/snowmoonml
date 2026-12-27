-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local concat = require("snowmoon.ops.primitives.concat")
local op = require("snowmoon.ops.registry").call
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local similarity = {}

local function finite_positive(value, label)
    assert(type(value) == "number", label .. " must be a positive finite number")
    value = dtype.scalar(value)
    assert(value > 0 and value < math.huge, label .. " must be a positive finite number")
    return value
end

local function pair(input1, input2, name)
    local first = assert(tensor.state(input1), name .. " expects input1 and input2 tensors")
    local second = assert(tensor.state(input2), name .. " expects input1 and input2 tensors")
    for _, current in ipairs({ first, second }) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " supports float32, float64, and bfloat16 tensors")
        assert(current.buffer.device == first.buffer.device, "tensor devices must match")
    end
    assert(layout.same_shape(first.shape, second.shape), name .. " requires matching input shapes")
    assert((first.buffer.dtype == "float64") == (second.buffer.dtype == "float64"),
        name .. " inputs must share float64 usage")
    local left = first.buffer.dtype == "bfloat16" and input1:cast("float32") or input1
    local right = second.buffer.dtype == "bfloat16" and input2:cast("float32") or input2
    return first.shape, left, right, first.buffer.device
end

function similarity.cosine_similarity(input1, input2, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "cosine_similarity options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "epsilon", "unknown cosine_similarity option: " .. tostring(key))
    end
    local shape, left, right = pair(input1, input2, "cosine_similarity")
    local rank = #shape
    assert(rank >= 1, "cosine_similarity expects a tensor with at least one axis")
    local axis = options.axis == nil and rank or options.axis
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
    assert(type(axis) == "number" and axis >= 1 and axis <= rank and axis % 1 == 0,
        "cosine_similarity axis must be a valid exact integer axis")
    local epsilon = finite_positive(options.epsilon == nil and 1e-8 or options.epsilon,
        "cosine_similarity epsilon")
    local dot = (left * right):sum(axis, false)
    local norm_left = (left * left):sum(axis, false):sqrt()
    local norm_right = (right * right):sum(axis, false):sqrt()
    local denominator = norm_left * norm_right
    local safe = op("where", denominator:lt(epsilon), epsilon, denominator)
    return dot / safe
end

function similarity.pairwise_distance(input1, input2, options)
    local first = assert(tensor.state(input1), "pairwise_distance expects input tensors")
    local second = assert(tensor.state(input2), "pairwise_distance expects input tensors")
    assert(first.buffer.dtype == second.buffer.dtype and first.buffer.device == second.buffer.device,
        "pairwise_distance inputs must share dtype and device")
    assert(first.buffer.dtype == "float32" or first.buffer.dtype == "float64" or first.buffer.dtype == "bfloat16",
        "pairwise_distance supports float32, float64, and bfloat16 tensors")
    if options == nil then options = {} end
    assert(type(options) == "table", "pairwise_distance options must be a table")
    for key in pairs(options) do
        assert(key == "p" or key == "eps" or key == "keepdim", "unknown pairwise_distance option: " .. tostring(key))
    end
    local p = options.p == nil and 2 or options.p
    assert(p == 1 or p == 2 or p == math.huge, "pairwise_distance p must be 1, 2, or math.huge")
    local eps = options.eps == nil and 1e-6 or options.eps
    assert(type(eps) == "number" and eps == eps and eps >= 0 and math.abs(eps) < math.huge,
        "pairwise_distance eps must be a finite non-negative number")
    local keepdim = options.keepdim
    assert(keepdim == nil or type(keepdim) == "boolean", "pairwise_distance keepdim must be a boolean")
    local narrow = first.buffer.dtype == "bfloat16"
    local left = narrow and input1:cast("float32") or input1
    local right = narrow and input2:cast("float32") or input2
    local difference = left - right
    if eps ~= 0 then difference = difference + eps end
    local rank = #difference:shape()
    if rank == 0 then
        difference = difference:reshape({ 1 })
        rank = 1
    end
    local magnitude = difference:abs()
    local distance
    if p == 1 then
        distance = magnitude:sum(rank, keepdim == true)
    elseif p == math.huge then
        distance = magnitude:max(rank, keepdim == true)
    else
        distance = (difference * difference):sum(rank, keepdim == true):sqrt()
    end
    if rank == 1 and #assert(tensor.state(input1)).shape == 0 then
        if keepdim ~= true then distance = distance:reshape({}) end
    end
    return narrow and distance:cast("bfloat16") or distance
end

function similarity.pdist(input, options)
    local state = assert(tensor.state(input), "pdist expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "pdist supports float32, float64, and bfloat16 tensors")
    assert(#state.shape == 2, "pdist expects a rank-2 {rows, features} tensor")
    if options == nil then options = {} end
    assert(type(options) == "table", "pdist options must be a table")
    for key in pairs(options) do
        assert(key == "p", "unknown pdist option: " .. tostring(key))
    end
    local p = options.p == nil and 2 or options.p
    assert(type(p) == "number" and (p == math.huge or (p > 0 and p < math.huge)),
        "pdist p must be positive or math.huge")
    local rows = state.shape[1]
    if rows < 2 then return tensor.empty({ 0 }, state.buffer.device, format) end
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local parts = {}
    for first = 1, rows - 1 do
        for second = first + 1, rows do
            local difference = value:select(1, first) - value:select(1, second)
            local magnitude = op("abs", difference)
            local distance
            if p == math.huge then
                distance = op("max", magnitude, 1, false)
            elseif p == 1 then
                distance = op("sum", magnitude, 1, false)
            elseif p == 2 then
                distance = op("sqrt", op("sum", op("mul", difference, difference), 1, false))
            else
                distance = op("pow", op("sum", op("pow", magnitude, p), 1, false), 1 / p)
            end
            parts[#parts + 1] = distance:reshape({ 1 })
        end
    end
    local result = concat.concat(parts, 1)
    return narrow and result:cast("bfloat16") or result
end

function similarity.PairwiseDistance(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "PairwiseDistance options must be a table")
    for key in pairs(options) do
        assert(key == "p" or key == "eps" or key == "keepdim",
            "unknown PairwiseDistance option: " .. tostring(key))
    end
    local p = options.p == nil and 2 or options.p
    assert(p == 1 or p == 2 or p == math.huge, "PairwiseDistance p must be 1, 2, or math.huge")
    local eps = options.eps == nil and 1e-6 or options.eps
    assert(type(eps) == "number" and eps == eps and eps >= 0 and math.abs(eps) < math.huge,
        "PairwiseDistance eps must be a finite non-negative number")
    local keepdim = options.keepdim
    assert(keepdim == nil or type(keepdim) == "boolean", "PairwiseDistance keepdim must be a boolean")
    local copy = { p = p, eps = eps, keepdim = keepdim == true }
    local layer = Module(function(_, input1, input2)
        return similarity.pairwise_distance(input1, input2, copy)
    end)
    layer.p, layer.eps, layer.keepdim = p, eps, keepdim == true
    return layer
end

function similarity.CosineSimilarity(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "CosineSimilarity options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "epsilon", "unknown CosineSimilarity option: " .. tostring(key))
    end
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    local layer = Module(function(_, input1, input2)
        return similarity.cosine_similarity(input1, input2, copy)
    end)
    layer.options = copy
    return layer
end

local function cosine_options(options, name)
    if options == nil then options = {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin" or key == "epsilon",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, name)
    local margin = options.margin == nil and 0 or options.margin
    assert(type(margin) == "number", name .. " margin must be a finite number")
    margin = dtype.scalar(margin)
    assert(margin == margin and math.abs(margin) < math.huge, name .. " margin must be a finite number")
    local epsilon = finite_positive(options.epsilon == nil and 1e-8 or options.epsilon, name .. " epsilon")
    return reduction, margin, epsilon
end

local function check_binary_target(target, shape, name, device)
    local state = assert(tensor.state(target), name .. " expects a target tensor")
    local format = state.buffer.dtype
    assert(state.buffer.device == device, "tensor devices must match")
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " supports float32, float64, and bfloat16 targets")
    assert(layout.same_shape(state.shape, shape), name .. " target shape must match leading input dimensions")
    local value = format == "bfloat16" and target:cast("float32") or target
    if not capture.current() and not replay.current() then
        local valid = op("where", value:eq(1), 1, op("where", value:eq(-1), 1, 0))
        assert(valid:sum():get() == value:numel(), name .. " target must contain only 1 or -1")
    end
    return value
end

function similarity.cosine_embedding_loss(input1, input2, target, options)
    local reduction, margin, epsilon = cosine_options(options, "cosine_embedding_loss")
    local shape, left, right, device = pair(input1, input2, "cosine_embedding_loss")
    local rank = #shape
    assert(rank >= 2, "cosine_embedding_loss expects at least two input dimensions")
    local leading = {}
    for axis = 1, rank - 1 do leading[axis] = shape[axis] end
    local target_value = check_binary_target(target, leading, "cosine_embedding_loss", device)
    local cosine = similarity.cosine_similarity(left, right, { axis = rank, epsilon = epsilon })
    local positive = 1 - cosine
    local raw_negative = cosine - margin
    local negative = op("where", raw_negative:gt(0), raw_negative, 0)
    local values = op("where", target_value:eq(1), positive, negative)
    return loss.reduce(values, reduction)
end

function similarity.CosineEmbeddingLoss(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "CosineEmbeddingLoss options must be a table")
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    local layer = Module(function(_, input1, input2, target)
        return similarity.cosine_embedding_loss(input1, input2, target, copy)
    end)
    layer.options = copy
    return layer
end

return similarity
