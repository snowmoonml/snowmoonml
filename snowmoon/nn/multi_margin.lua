-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local multi_margin = {}

function multi_margin.multi_margin_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected multi-margin loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin" or key == "p",
            "unknown multi-margin loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "multi-margin loss")
    local margin = options.margin == nil and 1 or options.margin
    assert(type(margin) == "number", "MultiMarginLoss margin must be a non-negative finite FP32 value")
    margin = dtype.scalar(margin)
    assert(margin >= 0 and margin < math.huge,
        "MultiMarginLoss margin must be a non-negative finite FP32 value")
    local p = options.p == nil and 1 or options.p
    assert(p == 1 or p == 2, "MultiMarginLoss p must be 1 or 2")
    local source = assert(tensor.state(predictions), "multi-margin loss expects predictions and targets tensors")
    local target_state = assert(tensor.state(targets), "multi-margin loss expects predictions and targets tensors")
    local format = source.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "multi-margin loss expects float32, float64, or bfloat16 predictions")
    assert(target_state.buffer.dtype == "int32" or target_state.buffer.dtype == "int64",
        "multi-margin loss targets must be int32 or int64")
    assert(source.buffer.device == target_state.buffer.device, "tensor devices must match")
    local rank = #source.shape
    assert(rank >= 2, "multi-margin loss expects at least two prediction dimensions")
    local leading = {}
    local samples = 1
    for axis = 1, rank - 1 do
        leading[axis] = source.shape[axis]
        samples = samples * source.shape[axis]
    end
    assert(layout.same_shape(target_state.shape, leading),
        "multi-margin loss target shape must match leading prediction dimensions")
    local classes = source.shape[rank]
    local value = format == "bfloat16" and predictions:cast("float32") or predictions
    local matrix = value:contiguous():reshape({ samples, classes })
    local labels = targets:contiguous():reshape({ samples })
    local labels_column = labels:reshape({ samples, 1 })
    local ones = tensor.full_like(labels, 1, matrix:dtype()):reshape({ samples, 1 })
    local one_hot = op("scatter", tensor.full_like(matrix, 0, matrix:dtype()), labels_column, ones, 2)
    local true_scores = op("select_class", matrix, labels):reshape({ samples, 1 })
    local differences = margin - true_scores + matrix
    local hinge = op("where", differences:gt(0), differences, 0)
    if p == 2 then hinge = hinge * hinge end
    local selected = hinge * (1 - one_hot)
    local per_sample = selected:sum(2, false) / classes
    return loss.reduce(per_sample, reduction)
end

function multi_margin.MultiMarginLoss(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "MultiMarginLoss options must be a table")
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    local layer = Module(function(_, input, target)
        return multi_margin.multi_margin_loss(input, target, copy)
    end)
    layer.options = copy
    return layer
end

return multi_margin
