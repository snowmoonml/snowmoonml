-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binary_cross_entropy = require("snowmoon.nn.binary_cross_entropy")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")
local kl_div = require("snowmoon.nn.kl_div")
local regression_loss = require("snowmoon.nn.regression_loss")
local ctc_loss = require("snowmoon.ops.composites.ctc")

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

local function smooth_l1_forward(self, predictions, targets)
    return regression_loss.smooth_l1_loss(predictions, targets, self.options)
end

local function margin_ranking_forward(self, input1, input2, target)
    return regression_loss.margin_ranking_loss(input1, input2, target, self.options)
end

local function soft_margin_forward(self, predictions, targets)
    return regression_loss.soft_margin_loss(predictions, targets, self.options)
end

local function hinge_embedding_forward(self, predictions, targets)
    return regression_loss.hinge_embedding_loss(predictions, targets, self.options)
end

local function poisson_nll_forward(self, predictions, targets)
    return regression_loss.poisson_nll_loss(predictions, targets, self.options)
end

local function gaussian_nll_forward(self, predictions, targets, variance)
    return regression_loss.gaussian_nll_loss(predictions, targets, variance, self.options)
end

local function multilabel_soft_margin_forward(self, predictions, targets)
    return regression_loss.multilabel_soft_margin_loss(predictions, targets, self.options)
end

local function bce_probability_forward(self, predictions, targets)
    return regression_loss.binary_cross_entropy(predictions, targets, self.options)
end

local function hinge_forward(self, predictions, targets)
    return regression_loss.hinge_loss(predictions, targets, self.options)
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

function criteria.CTCLoss(blank)
    if blank == nil then blank = 1 end
    assert(type(blank) == "number" and blank >= 1 and blank < 2^53 and blank % 1 == 0,
        "CTCLoss blank must be a positive exact integer")
    local layer = Module(function(self, logits, targets, lengths)
        return ctc_loss(logits, targets, lengths, self.blank)
    end)
    layer.blank = blank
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

function criteria.SmoothL1Loss(options)
    return construct(smooth_l1_forward, options, "SmoothL1Loss")
end

function criteria.MarginRankingLoss(options)
    return construct(margin_ranking_forward, options, "MarginRankingLoss")
end

function criteria.SoftMarginLoss(options)
    return construct(soft_margin_forward, options, "SoftMarginLoss")
end

function criteria.HingeEmbeddingLoss(options)
    return construct(hinge_embedding_forward, options, "HingeEmbeddingLoss")
end

function criteria.PoissonNLLLoss(options)
    return construct(poisson_nll_forward, options, "PoissonNLLLoss")
end

function criteria.GaussianNLLLoss(options)
    return construct(gaussian_nll_forward, options, "GaussianNLLLoss")
end

function criteria.MultiLabelSoftMarginLoss(options)
    return construct(multilabel_soft_margin_forward, options, "MultiLabelSoftMarginLoss")
end

function criteria.BCELoss(options)
    return construct(bce_probability_forward, options, "BCELoss")
end

function criteria.HingeLoss(options)
    return construct(hinge_forward, options, "HingeLoss")
end

function criteria.BCEWithLogitsLoss(options)
    return construct(bce_forward, options, "BCEWithLogitsLoss")
end

function criteria.KLDivLoss(options)
    return construct(kl_forward, options, "KLDivLoss")
end

return criteria
