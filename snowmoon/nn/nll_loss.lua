-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")
require("snowmoon.ops.composites.cross_entropy")

local nll = {}
local int64 = dtype.resolve("int64")

local function integer_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a target tensor")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        name .. " targets must be int32 or int64")
    return state
end

function nll.nll_loss(log_probabilities, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected nll_loss options table")
    for key in pairs(options) do
        assert(key == "axis" or key == "reduction" or key == "ignore_index",
            "unknown nll_loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "nll_loss")
    local ignore = options.ignore_index
    local encoded_ignore
    if ignore ~= nil then
        local ok, value = pcall(int64.encode, ignore)
        assert(ok, "nll_loss ignore_index must be an exact signed integer")
        encoded_ignore = value
    end
    local source = assert(tensor.state(log_probabilities), "nll_loss expects a log-probability tensor")
    local format = source.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "nll_loss supports float32, float64, and bfloat16 tensors")
    local rank = #source.shape
    assert(rank >= 2, "nll_loss expects at least two input dimensions")
    local axis = options.axis == nil and rank or options.axis
    layout.index(axis, rank, "nll_loss class axis")
    local target_state = integer_tensor(targets, "nll_loss")
    assert(target_state.buffer.device == source.buffer.device, "tensor devices must match")
    local leading = {}
    local samples = 1
    for current = 1, rank do
        if current ~= axis then
            leading[#leading + 1] = source.shape[current]
            samples = samples * source.shape[current]
        end
    end
    assert(layout.same_shape(target_state.shape, leading),
        "nll_loss target shape must match leading input dimensions")
    local classes = source.shape[axis]
    local tensor_value = log_probabilities
    if format == "bfloat16" then tensor_value = tensor_value:cast("float32") end
    if axis ~= rank then
        local order = {}
        for current = 1, rank do order[current] = current end
        order[rank] = axis
        order[axis] = rank
        tensor_value = tensor_value:permute(order)
    end
    local matrix = tensor_value:reshape({ samples, classes })
    if not layout.is_contiguous(tensor.state(matrix)) then matrix = matrix:contiguous() end
    local labels = targets:contiguous():reshape({ samples })
    local active
    if encoded_ignore ~= nil then
        active = op("cross_entropy_targets", labels, 1, encoded_ignore, true)
        labels = op("cross_entropy_targets", labels, 1, encoded_ignore, false)
    end
    local losses = op("neg", op("select_class", matrix, labels))
    if active then losses = op("where", active, losses, 0) end
    if reduction == "none" then return losses:reshape(target_state.shape) end
    local total = losses:sum()
    if reduction == "sum" then return total end
    local denominator = active and active:sum() or samples
    if reduction == "parts" then return total, denominator end
    if active then
        local empty = denominator:eq(0)
        return op("where", empty, 0, total / op("where", empty, 1, denominator))
    end
    return total / denominator
end

function nll.NLLLoss(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "NLLLoss options must be a table")
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    local layer = Module(function(_, input, target) return nll.nll_loss(input, target, copy) end)
    layer.options = copy
    return layer
end

return nll
