-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local replay = require("snowmoon.core.replay")
local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local function residual(predictions, targets)
    predictions, targets = loss.inputs(predictions, targets, "regression loss")
    return predictions - targets
end

local function loss_options(options, huber)
    if options == nil then return "mean", 1 end
    assert(type(options) == "table", "expected regression loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or (huber and key == "delta"),
            "unknown regression loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "regression loss")
    local delta = options.delta == nil and 1 or options.delta
    assert(type(delta) == "number", "Huber delta must be a positive finite FP32 value")
    delta = dtype.scalar(delta)
    assert(delta > 0 and delta < math.huge, "Huber delta must be a positive finite FP32 value")
    return reduction, delta
end

local function mse_loss(predictions, targets, options)
    local reduction = loss_options(options)
    local error = residual(predictions, targets)
    return loss.reduce(error * error, reduction)
end

local function l1_loss(predictions, targets, options)
    local reduction = loss_options(options)
    return loss.reduce(residual(predictions, targets):abs(), reduction)
end

local function huber_loss(predictions, targets, options)
    local reduction, delta = loss_options(options, true)
    local magnitude = residual(predictions, targets):abs()
    local within_delta = op("le", magnitude, delta)
    local quadratic = op("where", within_delta, magnitude, 0)
    local linear = op("where", within_delta, 0, magnitude - 0.5 * delta)
    return loss.reduce(quadratic * (0.5 * quadratic) + delta * linear, reduction)
end

local function smooth_l1_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected smooth L1 loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "beta", "unknown smooth L1 loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "smooth L1 loss")
    local beta = options.beta == nil and 1 or options.beta
    assert(type(beta) == "number", "SmoothL1Loss beta must be a positive finite FP32 value")
    beta = dtype.scalar(beta)
    assert(beta > 0 and beta < math.huge, "SmoothL1Loss beta must be a positive finite FP32 value")
    local error = residual(predictions, targets)
    local magnitude = error:abs()
    local within = op("lt", magnitude, beta)
    local quadratic = 0.5 * error * error / beta
    local linear = magnitude - 0.5 * beta
    return loss.reduce(op("where", within, quadratic, linear), reduction)
end

local function margin_ranking_loss(input1, input2, target, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected margin ranking loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin",
            "unknown margin ranking loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "margin ranking loss")
    local margin = options.margin == nil and 0 or options.margin
    assert(type(margin) == "number", "MarginRankingLoss margin must be a non-negative finite FP32 value")
    margin = dtype.scalar(margin)
    assert(margin >= 0 and margin < math.huge,
        "MarginRankingLoss margin must be a non-negative finite FP32 value")
    local first_state = assert(tensor.state(input1), "margin ranking loss expects input1 and input2 tensors")
    local second_state = assert(tensor.state(input2), "margin ranking loss expects input1 and input2 tensors")
    local target_state = assert(tensor.state(target), "margin ranking loss expects a target tensor")
    for _, current in ipairs({ first_state, second_state, target_state }) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "margin ranking loss expects float32, float64, or bfloat16 tensors")
        assert(current.buffer.device == first_state.buffer.device, "tensor devices must match")
    end
    if first_state.buffer.dtype == "float64" or second_state.buffer.dtype == "float64"
        or target_state.buffer.dtype == "float64" then
        assert(first_state.buffer.dtype == "float64" and second_state.buffer.dtype == "float64"
            and target_state.buffer.dtype == "float64",
            "margin ranking loss float64 tensors must share dtype")
    end
    assert(layout.same_shape(first_state.shape, second_state.shape)
        and layout.same_shape(first_state.shape, target_state.shape),
        "margin ranking loss requires matching shapes")
    local left = first_state.buffer.dtype == "bfloat16" and input1:cast("float32") or input1
    local right = second_state.buffer.dtype == "bfloat16" and input2:cast("float32") or input2
    local scale = target_state.buffer.dtype == "bfloat16" and target:cast("float32") or target
    local raw = margin - scale * (left - right)
    local values = op("where", raw:gt(0), raw, 0)
    return loss.reduce(values, reduction)
end

local function soft_margin_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected soft margin loss options table")
    for key in pairs(options) do
        assert(key == "reduction", "unknown soft margin loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "soft margin loss")
    predictions, targets = loss.inputs(predictions, targets, "soft margin loss")
    local raw = op("neg", predictions * targets)
    return loss.reduce(op("softplus", raw), reduction)
end

local function hinge_embedding_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected hinge embedding loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin",
            "unknown hinge embedding loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "hinge embedding loss")
    local margin = options.margin == nil and 1 or options.margin
    assert(type(margin) == "number", "HingeEmbeddingLoss margin must be a non-negative finite FP32 value")
    margin = dtype.scalar(margin)
    assert(margin >= 0 and margin < math.huge,
        "HingeEmbeddingLoss margin must be a non-negative finite FP32 value")
    predictions, targets = loss.inputs(predictions, targets, "hinge embedding loss")
    if not capture.current() and not replay.current() then
        local valid = op("where", targets:eq(1), 1, op("where", targets:eq(-1), 1, 0))
        assert(valid:sum():get() == predictions:numel(), "hinge embedding loss target must contain only 1 or -1")
    end
    local raw = margin - predictions
    local negative = op("where", raw:gt(0), raw, 0)
    local values = op("where", targets:eq(1), predictions, negative)
    return loss.reduce(values, reduction)
end

local function poisson_nll_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected Poisson NLL loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "log_input" or key == "full" or key == "eps",
            "unknown Poisson NLL loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "Poisson NLL loss")
    local log_input, full = options.log_input, options.full
    if log_input == nil then log_input = true end
    if full == nil then full = false end
    assert(type(log_input) == "boolean", "PoissonNLLLoss log_input must be a boolean")
    assert(type(full) == "boolean", "PoissonNLLLoss full must be a boolean")
    local eps = options.eps == nil and 1e-8 or options.eps
    assert(type(eps) == "number", "PoissonNLLLoss eps must be a positive finite FP32 value")
    eps = dtype.scalar(eps)
    assert(eps > 0 and eps < math.huge, "PoissonNLLLoss eps must be a positive finite FP32 value")
    predictions, targets = loss.inputs(predictions, targets, "Poisson NLL loss")
    if not capture.current() and not replay.current() then
        local negative = op("where", targets:lt(0), 1, 0)
        assert(negative:sum():get() == 0, "PoissonNLLLoss target must be non-negative")
    end
    local values
    if log_input then
        values = op("exp", predictions) - targets * predictions
    else
        values = predictions - targets * op("log", predictions + eps)
    end
    if full then
        local extra = op("where", targets:gt(0), targets * op("log", targets) - targets, 0)
        values = values + extra
    end
    return loss.reduce(values, reduction)
end

local function gaussian_inputs(predictions, targets, variance, name)
    local first = assert(tensor.state(predictions), name .. " expects predictions, targets, and variance tensors")
    local second = assert(tensor.state(targets), name .. " expects predictions, targets, and variance tensors")
    local third = assert(tensor.state(variance), name .. " expects predictions, targets, and variance tensors")
    for _, current in ipairs({ first, second, third }) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " expects float32, float64, or bfloat16 tensors")
        assert(current.buffer.device == first.buffer.device, "tensor devices must match")
        assert(layout.same_shape(first.shape, current.shape), name .. " requires matching shapes")
    end
    if first.buffer.dtype == "float64" or second.buffer.dtype == "float64"
        or third.buffer.dtype == "float64" then
        assert(first.buffer.dtype == "float64" and second.buffer.dtype == "float64"
            and third.buffer.dtype == "float64", name .. " float64 tensors must share dtype")
    end
    local function wide(value, current)
        return current.buffer.dtype == "bfloat16" and value:cast("float32") or value
    end
    return wide(predictions, first), wide(targets, second), wide(variance, third)
end

local function gaussian_nll_loss(predictions, targets, variance, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected Gaussian NLL loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "full" or key == "eps",
            "unknown Gaussian NLL loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "Gaussian NLL loss")
    local full = options.full
    if full == nil then full = false end
    assert(type(full) == "boolean", "GaussianNLLLoss full must be a boolean")
    local eps = options.eps == nil and 1e-6 or options.eps
    assert(type(eps) == "number", "GaussianNLLLoss eps must be a positive finite FP32 value")
    eps = dtype.scalar(eps)
    assert(eps > 0 and eps < math.huge, "GaussianNLLLoss eps must be a positive finite FP32 value")
    local prediction, target, var = gaussian_inputs(predictions, targets, variance, "Gaussian NLL loss")
    local safe = op("where", var:lt(eps), eps, var)
    local difference = prediction - target
    local values = 0.5 * (op("log", safe) + (difference * difference) / safe)
    if full then values = values + 0.5 * math.log(2 * math.pi) end
    return loss.reduce(values, reduction)
end

local function multilabel_soft_margin_loss(predictions, targets, options)
    local reduction, axis = nil, nil
    if options == nil then options = {} end
    assert(type(options) == "table", "expected multilabel soft margin loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "axis",
            "unknown multilabel soft margin loss option: " .. tostring(key))
    end
    reduction = loss.reduction(options.reduction, "multilabel soft margin loss")
    predictions, targets = loss.inputs(predictions, targets, "multilabel soft margin loss")
    local rank = #predictions:shape()
    axis = options.axis == nil and rank or options.axis
    assert(type(axis) == "number" and axis >= 1 and axis <= rank and axis % 1 == 0,
        "multilabel soft margin loss axis must be a valid exact integer axis")
    local classes = predictions:shape()[axis]
    local positive = op("neg", op("softplus", op("neg", predictions)))
    local negative = op("neg", op("softplus", predictions))
    local terms = op("neg", targets * positive + (1 - targets) * negative)
    local per_sample = terms:sum(axis, false) / classes
    return loss.reduce(per_sample, reduction)
end

local function non_negative_weight(value, name)
    if value == nil then return nil end
    if type(value) == "number" then
        assert(value >= 0 and value < math.huge, name .. " must be finite and non-negative")
        return value
    end
    local state = assert(tensor.state(value), name .. " must be a number or tensor")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16",
        name .. " must be float32, float64, or bfloat16")
    return state.buffer.dtype == "bfloat16" and value:cast("float32") or value
end

local function binary_cross_entropy(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected binary cross-entropy options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "weight" or key == "pos_weight" or key == "epsilon",
            "unknown binary cross-entropy option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "binary cross-entropy")
    local epsilon = options.epsilon == nil and 1e-7 or options.epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge,
        "binary cross-entropy epsilon must be positive and finite")
    local weight = non_negative_weight(options.weight, "binary cross-entropy weight")
    local positive = non_negative_weight(options.pos_weight, "binary cross-entropy pos_weight")
    predictions, targets = loss.inputs(predictions, targets, "binary cross-entropy")
    local low, high = epsilon, 1 - epsilon
    local safe = op("where", predictions:lt(low), low, op("where", predictions:gt(high), high, predictions))
    local positive_target = positive and targets * positive or targets
    local values = -(positive_target * op("log", safe) + (1 - targets) * op("log1p", -safe))
    if weight then values = values * weight end
    return loss.reduce(values, reduction)
end

local function hinge_loss(predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected hinge loss options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "margin", "unknown hinge loss option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "hinge loss")
    local margin = options.margin == nil and 1 or options.margin
    assert(type(margin) == "number", "HingeLoss margin must be a non-negative finite FP32 value")
    margin = dtype.scalar(margin)
    assert(margin >= 0 and margin < math.huge, "HingeLoss margin must be a non-negative finite FP32 value")
    predictions, targets = loss.inputs(predictions, targets, "hinge loss")
    local raw = margin - targets * predictions
    return loss.reduce(op("where", raw:gt(0), raw, 0), reduction)
end

return { mse_loss = mse_loss, l1_loss = l1_loss, huber_loss = huber_loss,
    binary_cross_entropy = binary_cross_entropy, hinge_loss = hinge_loss,
    multilabel_soft_margin_loss = multilabel_soft_margin_loss,
    smooth_l1_loss = smooth_l1_loss, margin_ranking_loss = margin_ranking_loss,
    soft_margin_loss = soft_margin_loss, hinge_embedding_loss = hinge_embedding_loss,
    poisson_nll_loss = poisson_nll_loss, gaussian_nll_loss = gaussian_nll_loss }
