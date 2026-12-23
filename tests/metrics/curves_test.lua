-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_curves")
local binned_fixture = require("tests.fixtures.metrics_binned_curves")

return function(device)
    local placement = { device = device }
    local function ids(values, shape)
        return sm.indices(values, shape, placement)
    end
    local function float(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function slice(values, first_index, last_index)
        local result = {}
        for index = first_index, last_index do result[#result + 1] = values[index] end
        return result
    end
    local function near(actual, expected, label, tolerance)
        if expected == math.huge then
            assert(actual == math.huge, label .. " expected inf")
        else
            assert(math.abs(actual - expected) <= (tolerance or 1e-5),
                ("%s expected %.12g, got %.12g"):format(label, expected, actual))
        end
    end
    local function compare_curve(actual, expected, fields, label)
        for _, field in ipairs(fields) do
            assert(type(actual[field]) == "table", label .. " field " .. field)
            assert(#actual[field] == #expected[field],
                ("%s %s length expected %d got %d"):format(label, field, #expected[field], #actual[field]))
            for index = 1, #expected[field] do
                near(actual[field][index], expected[field][index], label .. " " .. field .. "[" .. index .. "]",
                    field == "thresholds" and 1e-5 or 1e-6)
            end
        end
    end
    local function compare_curves(actual, expected, fields, label)
        assert(#actual == #expected, label .. " class count")
        for class = 1, #expected do
            compare_curve(actual[class], expected[class], fields, label .. " class " .. class)
        end
    end

    local roc_fields = { "false_positive_rate", "true_positive_rate", "thresholds" }
    local pr_fields = { "precision", "recall", "thresholds" }

    for _, case in ipairs(fixture.roc_cases) do
        local metric = sm.metrics.roc_curve(case.options)
        local middle = math.floor(#case.labels / 2)
        metric:update(float(slice(case.scores, 1, middle), { middle }),
            ids(slice(case.labels, 1, middle)))
        local remaining = #case.labels - middle
        metric:update(float(slice(case.scores, middle + 1, #case.scores), { remaining }),
            ids(slice(case.labels, middle + 1, #case.labels)))
        compare_curve(metric:compute(), case.expected, roc_fields, "roc " .. case.name)
        local reset_curve = metric:reset():compute()
        assert(#reset_curve.thresholds == 0 and #reset_curve.false_positive_rate == 0,
            "roc reset " .. case.name)
    end
    for _, case in ipairs(fixture.pr_cases) do
        local metric = sm.metrics.precision_recall_curve(case.options)
        metric:update(float(case.scores, { #case.scores }), ids(case.labels))
        compare_curve(metric:compute(), case.expected, pr_fields, "precision_recall " .. case.name)
        local reset_curve = metric:reset():compute()
        assert(#reset_curve.thresholds == 0 and #reset_curve.precision == 0,
            "precision_recall reset " .. case.name)
    end

    local multi = fixture.multiclass
    local multi_roc = sm.metrics.roc_curve({ num_classes = multi.num_classes })
    multi_roc:update(float(multi.scores, { #multi.labels, multi.num_classes }), ids(multi.labels))
    compare_curves(multi_roc:compute(), multi.roc, roc_fields, "multiclass roc")
    local multi_pr = sm.metrics.precision_recall_curve({ num_classes = multi.num_classes })
    multi_pr:update(float(multi.scores, { #multi.labels, multi.num_classes }), ids(multi.labels))
    compare_curves(multi_pr:compute(), multi.pr, pr_fields, "multiclass precision_recall")

    -- Multiclass logits softmax equivalence and non-contiguous class axis.
    local logit_values = {}
    for index = 1, #multi.scores do logit_values[index] = math.log(multi.scores[index]) end
    local multi_roc_logits = sm.metrics.roc_curve({ num_classes = multi.num_classes, axis = 1 })
    local logit_matrix = float(logit_values, { #multi.labels, multi.num_classes })
    multi_roc_logits:update(logit_matrix:transpose(1, 2), ids(multi.labels))
    compare_curves(multi_roc_logits:compute(), multi.roc, roc_fields, "multiclass roc auto logits axis")
    local explicit_logits = sm.metrics.precision_recall_curve({ num_classes = multi.num_classes,
        axis = 1, from_logits = true })
    explicit_logits:update(logit_matrix:transpose(1, 2), ids(multi.labels))
    compare_curves(explicit_logits:compute(), multi.pr, pr_fields, "multiclass pr explicit logits")

    -- Masks and ignore_index remove inactive samples; input format switching errors atomically.
    local masked_roc = sm.metrics.roc_curve({ positive_label = 2, ignore_index = 0 })
    masked_roc:update(float({ 0.1, 0.4, 0.99, 0.35, 0.8 }, { 5 }), ids({ 1, 1, 999, 2, 2 }), {
        mask = sm.tensor({ true, true, false, true, true }, nil, { device = device, dtype = "bool" }),
    })
    compare_curve(masked_roc:compute(), fixture.roc_cases[1].expected, roc_fields, "roc mask")
    local before = masked_roc:compute()
    check.fails("binary ranking scores must match the target shape", function()
        masked_roc:update(float({ 0.1, 0.2 }, { 2 }), ids({ 1, 2, 3 }))
    end)
    compare_curve(masked_roc:compute(), before, roc_fields, "roc rollback")
    local masked_pr = sm.metrics.precision_recall_curve({ positive_label = 2, ignore_index = 0 })
    masked_pr:update(float({ 0.1, 0.4, 0.99, 0.35, 0.8 }, { 5 }), ids({ 1, 1, 0, 2, 2 }), {
        mask = sm.tensor({ true, true, false, true, true }, nil, { device = device, dtype = "bool" }),
    })
    compare_curve(masked_pr:compute(), fixture.pr_cases[1].expected, pr_fields, "pr mask")

    local format_change = sm.metrics.roc_curve({ num_classes = 3 })
    format_change:update(float({ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }, { 2, 3 }), ids({ 1, 2 }))
    check.fails("ranking input format changed between updates", function()
        format_change:update(float({ 0.1, 0.2 }, { 2 }), ids({ 1, 2 }))
    end)

    check.fails("average is not supported by curve metrics", function()
        sm.metrics.roc_curve({ average = "macro" })
    end)
    check.fails("drop_intermediate is only supported by curve metrics", function()
        sm.metrics.roc_auc({ drop_intermediate = false })
    end)
    check.fails("roc_curve drop_intermediate must be a boolean", function()
        sm.metrics.roc_curve({ drop_intermediate = 1 })
    end)
    check.fails("max_fpr is only supported by roc_auc", function()
        sm.metrics.roc_curve({ max_fpr = 0.5 })
    end)
    check.fails("unknown metric option: typo", function()
        sm.metrics.precision_recall_curve({ typo = true })
    end)
    check.fails("ranking metric expects floating-point prediction scores", function()
        sm.metrics.roc_curve():update(ids({ 1, 2 }), ids({ 1, 2 }))
    end)
    check.fails("binary ranking targets must be class IDs 1 or 2", function()
        sm.metrics.roc_curve():update(float({ 0.1, 0.2 }, { 2 }), ids({ 1, 3 }))
    end)
    check.fails("binary ranking scores must match the target shape", function()
        sm.metrics.roc_curve():update(float({ 0.1, 0.2 }, { 2 }), ids({ 1, 2, 1 }))
    end)
    check.fails("positive_label applies only to binary ranking metrics", function()
        sm.metrics.roc_curve({ positive_label = 1 }):update(
            float({ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }, { 2, 3 }), ids({ 1, 2 }))
    end)
    check.fails("ranking prediction scores must be finite", function()
        sm.metrics.precision_recall_curve():update(float({ 0 / 0, 0.2 }, { 2 }), ids({ 1, 2 }))
    end)

    -- Threshold-binned bounded-memory curves with weights/masks/ignore.
    for _, case in ipairs(binned_fixture.cases) do
        local metric = sm.metrics[case.metric](case.options)
        local function update_options(first_row, last_row)
            local out = nil
            if case.weights or case.mask then out = {} end
            if case.weights then
                local weights = {}
                for index = first_row, last_row do weights[#weights + 1] = case.weights[index] end
                out.sample_weight = float(weights, { last_row - first_row + 1 })
            end
            if case.mask then
                local mask = {}
                for index = first_row, last_row do mask[#mask + 1] = case.mask[index] end
                out.mask = sm.tensor(mask, { last_row - first_row + 1 }, { device = device, dtype = "bool" })
            end
            return out
        end
        local function slice_rows(first_row, last_row)
            if #case.shape == 1 then
                return slice(case.scores, first_row, last_row), { last_row - first_row + 1 },
                    slice(case.targets, first_row, last_row)
            end
            local width = case.shape[2]
            local scores, targets = {}, {}
            for row = first_row, last_row do
                for column = 1, width do scores[#scores + 1] = case.scores[(row - 1) * width + column] end
                targets[#targets + 1] = case.targets[row]
            end
            return scores, { last_row - first_row + 1, width }, targets
        end
        local function compare_expected(actual, expected, label)
            local fields = case.metric == "roc_curve" and roc_fields or pr_fields
            if #case.shape == 1 then
                compare_curve(actual, expected, fields, label)
            else
                compare_curves(actual, expected, fields, label)
            end
        end
        local rows = #case.targets
        local first_scores, first_shape, first_targets = slice_rows(1, rows)
        metric:update(float(first_scores, first_shape), ids(first_targets), update_options(1, rows))
        compare_expected(metric:compute(), case.expected, "binned " .. case.name)
        -- Streaming split across two updates preserves bin counts.
        local split = math.floor(rows / 2)
        local streamed = sm.metrics[case.metric](case.options)
        local scores1, shape1, targets1 = slice_rows(1, split)
        streamed:update(float(scores1, shape1), ids(targets1), update_options(1, split))
        local scores2, shape2, targets2 = slice_rows(split + 1, rows)
        streamed:update(float(scores2, shape2), ids(targets2), update_options(split + 1, rows))
        compare_expected(streamed:compute(), case.expected, "binned stream " .. case.name)
        local reset_curve = metric:reset():compute()
        assert(#reset_curve.thresholds == 0, "binned reset " .. case.name)
    end
    local binned_before_metric = sm.metrics.roc_curve({ positive_label = 1, thresholds = 3 })
    binned_before_metric:update(float({ 0.1, 0.9 }, { 2 }), ids({ 1, 2 }))
    local binned_before = binned_before_metric:compute()
    check.fails("binary ranking targets must be class IDs 1 or 2", function()
        binned_before_metric:update(float({ 0.2 }, { 1 }), ids({ 3 }))
    end)
    compare_curve(binned_before_metric:compute(), binned_before, roc_fields, "binned rollback")
    check.fails("thresholds is only supported by curve metrics", function()
        sm.metrics.roc_auc({ thresholds = 5 })
    end)
    check.fails("thresholds is only supported by curve metrics", function()
        sm.metrics.average_precision({ thresholds = 5 })
    end)
    check.fails("curve thresholds integer must be an integer >= 2", function()
        sm.metrics.roc_curve({ thresholds = 1 })
    end)
    check.fails("curve thresholds integer must be an integer >= 2", function()
        sm.metrics.roc_curve({ thresholds = 2.5 })
    end)
    check.fails("curve thresholds list must be non-empty", function()
        sm.metrics.roc_curve({ thresholds = {} })
    end)
    check.fails("curve thresholds must be strictly increasing", function()
        sm.metrics.roc_curve({ thresholds = { 0.5, 0.2 } })
    end)
    check.fails("curve thresholds must be strictly increasing", function()
        sm.metrics.roc_curve({ thresholds = { 0.5, 0.5 } })
    end)
    check.fails("curve thresholds must be numbers in [0, 1]", function()
        sm.metrics.roc_curve({ thresholds = { 0.5, 1.2 } })
    end)
    check.fails("curve thresholds must be an integer >= 2 or a list of numbers in [0, 1]", function()
        sm.metrics.roc_curve({ thresholds = "bad" })
    end)
    check.fails("drop_intermediate is only supported for exact curves", function()
        sm.metrics.roc_curve({ thresholds = 4, drop_intermediate = false })
    end)
    print("PASS " .. device .. " ROC and precision-recall curves, including threshold-binned bounded curves")
end
