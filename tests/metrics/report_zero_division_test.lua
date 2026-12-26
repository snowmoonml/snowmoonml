-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function ids(values)
    return sm.indices(values, { #values })
end
local predictions = ids({ 1, 1, 2, 2 })
local targets = ids({ 1, 1, 1, 1 })
local zero = sm.metrics.classification_report({ num_classes = 2, zero_division = 0 })
zero:update(predictions, targets)
local zero_report = zero:compute()
assert(zero_report.classes[2].precision == 0 and zero_report.classes[2].recall == 0
    and zero_report.classes[2].f1 == 0)
local one = sm.metrics.classification_report({ num_classes = 2, zero_division = 1 })
one:update(predictions, targets)
local one_report = one:compute()
assert(one_report.classes[2].precision == 0 and one_report.classes[2].recall == 1
    and one_report.classes[2].f1 == 0)
assert(math.abs(one_report.macro.recall - 0.75) < 1e-12)
local warn = sm.metrics.classification_report({ num_classes = 2, zero_division = "warn" })
warn:update(predictions, targets)
assert(warn:compute().classes[2].recall == 0)
local only = sm.metrics.classification_report({ num_classes = 2, labels = { 2 }, zero_division = 1 })
only:update(ids({ 1, 1, 1 }), ids({ 1, 1, 1 }))
local only_report = only:compute()
assert(only_report.classes[1].precision == 1 and only_report.classes[1].recall == 1
    and only_report.classes[1].f1 == 1)
local support_one = sm.metrics.precision_recall_fscore_support({
    num_classes = 2, average = "none", zero_division = 1,
})
support_one:update(predictions, targets)
local precision, recall, f1 = support_one:compute()
assert(precision[2] == 0 and recall[2] == 1 and f1[2] == 0)
local micro = sm.metrics.precision_recall_fscore_support({ num_classes = 2, average = "micro", zero_division = 1 })
micro:update(ids({ 1 }), ids({ 2 }))
local mp, mr, mf = micro:compute()
assert(mp == 0 and mr == 0 and mf == 0)
local empty_micro = sm.metrics.precision_recall_fscore_support({
    num_classes = 2, average = "micro", zero_division = 1,
})
empty_micro:update(ids({}), ids({}))
local ep, er, ef = empty_micro:compute()
assert(ep == 1 and er == 1 and ef == 1)
check.fails("zero_division must be 0, 1, or 'warn'", function()
    sm.metrics.classification_report({ num_classes = 2, zero_division = 2 })
end)
check.fails("zero_division must be 0, 1, or 'warn'", function()
    sm.metrics.precision_recall_fscore_support({ num_classes = 2, zero_division = "bad" })
end)
print("PASS classification report zero_division 0/1/warn per-class, macro, micro, labels, and validation")
