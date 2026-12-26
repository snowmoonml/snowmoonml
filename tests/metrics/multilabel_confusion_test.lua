-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function matrix(values, labels)
    local count = labels and #labels or 3
    assert(type(values) == "table")
    local result = {}
    local index = 1
    for row = 1, count do
        result[row] = { { values[index], values[index + 1] }, { values[index + 2], values[index + 3] } }
        index = index + 4
    end
    return result
end

local function same(actual, expected, message)
    assert(#actual == #expected, message .. ": row count")
    for row = 1, #expected do
        for a = 1, 2 do
            for b = 1, 2 do
                assert(math.abs(actual[row][a][b] - expected[row][a][b]) < 1e-12,
                    ("%s: [%d][%d][%d] expected %.12g got %.12g"):format(
                        message or "matrix", row, a, b, expected[row][a][b], actual[row][a][b]))
            end
        end
    end
end

local targets = sm.indices({ 0, 1, 1, 1, 1, 0, 0, 0, 0 }, { 3, 3 })
local predictions = sm.indices({ 0, 0, 1, 1, 1, 0, 0, 1, 0 }, { 3, 3 })
local expected = {
    { { 2, 0 }, { 0, 1 } },
    { { 0, 1 }, { 1, 1 } },
    { { 2, 0 }, { 0, 1 } },
}
local metric = sm.metrics.multilabel_confusion_matrix({ num_labels = 3 })
metric:update(predictions, targets)
same(metric:compute(), expected, "full")

local ordered = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, labels = { 3, 1 } })
ordered:update(predictions, targets)
same(ordered:compute(), { expected[3], expected[1] }, "labels order")

local samplewise = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, samplewise = true })
samplewise:update(predictions, targets)
same(samplewise:compute(), {
    { { 1, 0 }, { 1, 1 } },
    { { 1, 0 }, { 0, 2 } },
    { { 2, 1 }, { 0, 0 } },
}, "samplewise")

local sample_labels = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, samplewise = true, labels = { 3 } })
sample_labels:update(predictions, targets)
same(sample_labels:compute(), {
    { { 0, 0 }, { 0, 1 } },
    { { 1, 0 }, { 0, 0 } },
    { { 1, 0 }, { 0, 0 } },
}, "samplewise labels")

local weighted = sm.metrics.multilabel_confusion_matrix({ num_labels = 3 })
weighted:update(predictions, targets, { sample_weight = sm.tensor({ 1, 2, 3 }, { 3 }) })
same(weighted:compute(), matrix({ 4, 0, 0, 2, 0, 3, 1, 2, 5, 0, 0, 1 }), "weights")

local zero_weight = sm.metrics.multilabel_confusion_matrix({ num_labels = 3 })
zero_weight:update(predictions, targets, { sample_weight = sm.tensor({ 0, 1, 2 }, { 3 }) })
same(zero_weight:compute(), matrix({ 2, 0, 0, 1, 0, 2, 0, 1, 3, 0, 0, 0 }), "zero weights")

local masked = sm.metrics.multilabel_confusion_matrix({ num_labels = 3 })
masked:update(predictions, targets, { mask = sm.tensor({ 0, 0, 1, 0, 0, 0, 0, 1, 0 }, { 3, 3 }) })
same(masked:compute(), matrix({ 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1 }), "mask")

local ignored = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, ignore_index = 1 })
ignored:update(predictions, targets)
same(ignored:compute(), matrix({ 2, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0 }), "ignore")

local logits = sm.tensor({ -2, -2, 2, 2, 2, -2, -2, 2, -2 }, { 3, 3 })
local from_logits = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, from_logits = true })
from_logits:update(logits, targets)
same(from_logits:compute(), {
    { { 2, 0 }, { 0, 1 } },
    { { 0, 1 }, { 1, 1 } },
    { { 2, 0 }, { 0, 1 } },
}, "from_logits")

local streamed = sm.metrics.multilabel_confusion_matrix({ num_labels = 3 })
streamed:update(predictions:slice(1, 1, 1), targets:slice(1, 1, 1))
streamed:update(predictions:slice(1, 2, 3), targets:slice(1, 2, 3))
same(streamed:compute(), expected, "streamed")
streamed:reset()
same(streamed:compute(), {
    { { 0, 0 }, { 0, 0 } },
    { { 0, 0 }, { 0, 0 } },
    { { 0, 0 }, { 0, 0 } },
}, "reset")

local streamed_samplewise = sm.metrics.multilabel_confusion_matrix({ num_labels = 3, samplewise = true })
streamed_samplewise:update(predictions:slice(1, 1, 1), targets:slice(1, 1, 1))
streamed_samplewise:update(predictions:slice(1, 2, 3), targets:slice(1, 2, 3))
same(streamed_samplewise:compute(), {
    { { 1, 0 }, { 1, 1 } },
    { { 1, 0 }, { 0, 2 } },
    { { 2, 1 }, { 0, 0 } },
}, "samplewise streamed")
streamed_samplewise:reset()
assert(#streamed_samplewise:compute() == 0)

check.fails("num_labels must be a positive integer", function()
    sm.metrics.multilabel_confusion_matrix({})
end)
check.fails("unknown metric option", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, average = "macro" })
end)
check.fails("samplewise must be a boolean", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, samplewise = 1 })
end)
check.fails("labels must be a non-empty dense array", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, labels = {} })
end)
check.fails("labels must be unique", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, labels = { 1, 1 } })
end)
check.fails("labels must be within the label range", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, labels = { 4 } })
end)
check.fails("unknown metric update option", function()
    metric:update(predictions, targets, { extra = 1 })
end)
check.fails("probabilities must be in [0, 1]", function()
    sm.metrics.multilabel_confusion_matrix({ num_labels = 3, from_logits = false }):update(
        sm.tensor({ 1.2, 0, 0, 0, 0, 0, 0, 0, 0 }, { 3, 3 }), targets)
end)
print("PASS multilabel confusion matrix values, label ordering, samplewise, weights, masks, logits, streaming, reset, and validation")
