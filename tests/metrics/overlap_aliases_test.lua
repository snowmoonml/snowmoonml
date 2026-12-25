-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

assert(sm.metrics.dice == sm.metrics.f1)
assert(sm.metrics.dice_score == sm.metrics.f1)
assert(sm.metrics.dice_coefficient == sm.metrics.f1)
assert(sm.metrics.jaccard == sm.metrics.iou)
assert(sm.metrics.jaccard_score == sm.metrics.iou)
assert(sm.metrics.jaccard_index == sm.metrics.iou)
local targets = sm.tensor({ 1, 2, 2, 1 }, { 4 }, { dtype = "int64" })
local predictions = sm.tensor({ 1, 2, 1, 1 }, { 4 }, { dtype = "int64" })
local dice = sm.metrics.dice_score({ num_classes = 2, average = "micro" })
dice:update(predictions, targets)
local jaccard = sm.metrics.jaccard_index({ num_classes = 2, average = "micro" })
jaccard:update(predictions, targets)
assert(math.abs(dice:compute() - 2 * jaccard:compute() / (1 + jaccard:compute())) < 1e-6)
print("PASS dice/jaccard metric aliases")
