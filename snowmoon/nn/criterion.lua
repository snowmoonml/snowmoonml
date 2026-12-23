-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binary_cross_entropy = require("snowmoon.nn.binary_cross_entropy")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")
local kl_div = require("snowmoon.nn.kl_div")
local regression_loss = require("snowmoon.nn.regression_loss")

local criteria = {}

local function copy_options(options, name)
    if options == nil then return nil end
    assert(type(options) == "table", name .. " options must be a table")
    local copy = {}
    for key, value in pairs(options) do copy[key] = value end
    return copy
end

local function cross_entropy_forward(self, logits, targets)
    return cross_entropy(logits, targets, self.options)
end

local function mse_forward(self, predictions, targets)
    return regression_loss.mse_loss(predictions, targets, self.options)
end

local function l1_forward(self, predictions, targets)
    return regression_loss.l1_loss(predictions, targets, self.options)
end

local function huber_forward(self, predictions, targets)
    return regression_loss.huber_loss(predictions, targets, self.options)
end

local function bce_forward(self, logits, targets)
    return binary_cross_entropy(logits, targets, self.options)
end

local function kl_forward(self, log_predictions, targets)
    return kl_div(log_predictions, targets, self.options)
end

local function construct(forward, options, name)
    local layer = Module(forward)
    layer.options = copy_options(options, name)
    return layer
end

function criteria.CrossEntropyLoss(options)
    return construct(cross_entropy_forward, options, "CrossEntropyLoss")
end

function criteria.MSELoss(options)
    return construct(mse_forward, options, "MSELoss")
end

function criteria.L1Loss(options)
    return construct(l1_forward, options, "L1Loss")
end

function criteria.HuberLoss(options)
    return construct(huber_forward, options, "HuberLoss")
end

function criteria.BCEWithLogitsLoss(options)
    return construct(bce_forward, options, "BCEWithLogitsLoss")
end

function criteria.KLDivLoss(options)
    return construct(kl_forward, options, "KLDivLoss")
end

return criteria
