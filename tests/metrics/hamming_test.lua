-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local targets = sm.tensor({ 1, 2, 2, 1 }, { 4 }, { dtype = "int64" })
local predictions = sm.tensor({ 1, 2, 1, 1 }, { 4 }, { dtype = "int64" })
local loss = sm.metrics.hamming_loss({ num_classes = 2 })
loss:update(predictions, targets)
assert(math.abs(loss:compute() - 0.25) < 1e-6)
assert(sm.metrics.hamming_error == sm.metrics.hamming_loss)
assert(sm.metrics.error_rate == sm.metrics.hamming_loss)
assert(sm.metrics.misclassification_rate == sm.metrics.hamming_loss)
assert(sm.metrics.zero_one_loss == sm.metrics.hamming_loss)

local logits = sm.tensor({ 2, 0, 0, 2, 2, 0, 2, 0 }, { 4, 2 })
local logit_loss = sm.metrics.hamming_loss({ num_classes = 2 })
logit_loss:update(logits, targets)
assert(math.abs(logit_loss:compute() - 0.25) < 1e-6)
local weighted = sm.metrics.hamming_loss({ num_classes = 2 })
weighted:update(predictions, targets, { sample_weight = sm.tensor({ 1, 0, 2, 2 }, { 4 }) })
assert(math.abs(weighted:compute() - 0.4) < 1e-6)
local masked = sm.metrics.hamming_loss({ num_classes = 2 })
masked:update(predictions, targets, { mask = sm.tensor({ 1, 1, 0, 1 }, { 4 }, { dtype = "bool" }) })
assert(math.abs(masked:compute() - 0) < 1e-6)
local ignore = sm.metrics.hamming_loss({ num_classes = 2, ignore_index = 0 })
ignore:update(sm.tensor({ 1, 1 }, { 2 }, { dtype = "int64" }),
    sm.tensor({ 1, 0 }, { 2 }, { dtype = "int64" }))
assert(ignore:compute() == 0)
local streamed = sm.metrics.hamming_loss({ num_classes = 2 })
streamed:update(predictions:slice(1, 1, 2), targets:slice(1, 1, 2))
streamed:update(predictions:slice(1, 3, 4), targets:slice(1, 3, 4))
assert(math.abs(streamed:compute() - 0.25) < 1e-6)
check.fails("top_k exceeds num_classes", function()
    sm.metrics.hamming_loss({ num_classes = 2, top_k = 3 })
end)
print("PASS hamming_loss/error_rate/misclassification_rate/zero_one_loss metric aliases, masks, weights, logits")

local ml_targets = sm.tensor({ 1, 0, 1, 0, 0, 1 }, { 3, 2 }, { dtype = "int64" })
local ml_predictions = sm.tensor({ 1, 1, 1, 0, 1, 1 }, { 3, 2 }, { dtype = "int64" })
local ml_loss = sm.metrics.hamming_loss({ num_labels = 2 })
ml_loss:update(ml_predictions, ml_targets)
-- mismatches: (1,1) fp, (3,1) fp = 2 / 6 = 1/3
assert(math.abs(ml_loss:compute() - 1 / 3) < 1e-6)
local ml_alias = sm.metrics.multilabel_hamming({ num_labels = 2, average = "micro" })
ml_alias:update(ml_predictions, ml_targets)
assert(math.abs(ml_alias:compute() - 1 / 3) < 1e-6)
local ml_macro = sm.metrics.hamming_loss({ num_labels = 2, average = "macro" })
ml_macro:update(ml_predictions, ml_targets)
-- label1: fp1 fn0 -> 1/3; label2: fp1 fn1 tn? target [0,0,1]? wait columns: label1 targets 1,1,0 preds1,1,1 -> fp1, tn? 0 => 1/3; label2 targets0,0,1 preds1,0,1 -> fp1 =>1/3 -> macro 1/3
assert(math.abs(ml_macro:compute() - 1 / 3) < 1e-6)
local ml_weighted = sm.metrics.hamming_loss({ num_labels = 2 })
ml_weighted:update(ml_predictions, ml_targets,
    { sample_weight = sm.tensor({ 1, 0, 2 }, { 3 }) })
-- label1 mismatches sample3 weight2 =>2 / total weight4? targets: sample1 weight1, sample3 weight2 -> 4 elements; mismatch sample3 label1 weight2 => .5
assert(math.abs(ml_weighted:compute() - 0.5) < 1e-6)
print("PASS multilabel hamming_loss dispatch, macro/micro, sample weights")
