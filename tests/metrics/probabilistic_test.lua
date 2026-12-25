-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local targets = sm.tensor({ 1, 2, 1 }, { 3 }, { dtype = "int64" })
local probs = sm.tensor({
    0.8, 0.2,
    0.1, 0.9,
    0.6, 0.4,
}, { 3, 2 })
local brier = sm.metrics.brier_score({ num_classes = 2 })
brier:update(probs, targets)
-- classes=2, squared errors per sample sum: .08, .02, .32 -> mean over 6 = .07
assert(math.abs(brier:compute() - 0.07) < 1e-6)
local brier_alias = sm.metrics.brier_score_loss({ num_classes = 2 })
brier_alias:update(probs, targets)
assert(math.abs(brier_alias:compute() - 0.07) < 1e-6)
assert(sm.metrics.brier_score_loss == sm.metrics.brier_score)
local logits = sm.tensor({ math.log(0.8), math.log(0.2), math.log(0.1), math.log(0.9),
    math.log(0.6), math.log(0.4) }, { 3, 2 })
local log_brier = sm.metrics.brier_score({ num_classes = 2, from_logits = true })
log_brier:update(logits, targets)
assert(math.abs(log_brier:compute() - 0.07) < 1e-6)

local log_loss = sm.metrics.log_loss({ num_classes = 2, epsilon = 1e-12 })
log_loss:update(probs, targets)
local expected = (-math.log(0.8) - math.log(0.9) - math.log(0.6)) / 3
assert(math.abs(log_loss:compute() - expected) < 1e-6)
local log_loss_alias = sm.metrics.log_loss_score({ num_classes = 2, from_logits = true })
log_loss_alias:update(logits, targets)
assert(math.abs(log_loss_alias:compute() - expected) < 1e-6)
assert(sm.metrics.log_loss_score == sm.metrics.log_loss)
local zero_prob = sm.metrics.log_loss({ num_classes = 2, epsilon = 1e-5 })
zero_prob:update(sm.tensor({ 0, 1 }, { 1, 2 }), sm.tensor({ 1 }, { 1 }, { dtype = "int64" }))
assert(math.abs(zero_prob:compute() - math.log(1e5)) < 1e-6)

local ignored = sm.metrics.log_loss({ num_classes = 2, ignore_index = 0 })
ignored:update(sm.tensor({ 0.5, 0.5, 0.1, 0.9 }, { 2, 2 }),
    sm.tensor({ 0, 2 }, { 2 }, { dtype = "int64" }))
assert(math.abs(ignored:compute() + math.log(0.9)) < 1e-6)
local weighted = sm.metrics.brier_score({ num_classes = 2 })
weighted:update(probs, targets, { sample_weight = sm.tensor({ 1, 0, 2 }, { 3 }) })
-- sample 1: .08*1, sample 3: .32*2 => .72 / (1*2+2*2=6) = .12
assert(math.abs(weighted:compute() - 0.12) < 1e-6)
local masked = sm.metrics.brier_score({ num_classes = 2 })
masked:update(probs, targets, { mask = sm.tensor({ 1, 0, 1 }, { 3 }, { dtype = "bool" }) })
assert(math.abs(masked:compute() - (0.08 + 0.32) / 4) < 1e-6)
local streamed = sm.metrics.brier_score({ num_classes = 2 })
streamed:update(probs:slice(1, 1, 1), targets:slice(1, 1, 1))
streamed:update(probs:slice(1, 2, 3), targets:slice(1, 2, 3))
assert(math.abs(streamed:compute() - 0.07) < 1e-6)
local transposed = sm.tensor({ 0.8, 0.1, 0.6, 0.2, 0.9, 0.4 }, { 2, 3 })
local axis_metric = sm.metrics.brier_score({ num_classes = 2, axis = 1 })
axis_metric:update(transposed, targets)
assert(math.abs(axis_metric:compute() - 0.07) < 1e-6)

check.fails("num_classes must be a positive integer", function() sm.metrics.brier_score() end)
check.fails("num_classes must be a positive integer", function() sm.metrics.log_loss({ num_classes = 0 }) end)
check.fails("epsilon must be in (0, 1)", function()
    sm.metrics.log_loss({ num_classes = 2, epsilon = 0 })
end)
check.fails("class axis must equal num_classes", function()
    sm.metrics.brier_score({ num_classes = 3 }):update(probs, targets)
end)
print("PASS brier_score/log_loss streaming metrics, aliases, masking, weights, axis, validation")
