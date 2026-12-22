-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call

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

return { mse_loss = mse_loss, l1_loss = l1_loss, huber_loss = huber_loss }
