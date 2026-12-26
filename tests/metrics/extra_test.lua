-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_extra")
local extension_fixture = require("tests.fixtures.metrics_ranking_ovo_micro")

return function(device)
    local placement = { device = device }

    local function float_tensor(spec)
        return sm.tensor(spec.values, spec.shape, { device = device, dtype = "float32" })
    end

    local function label_tensor(spec)
        return sm.tensor(spec.values, spec.shape, { device = device, dtype = "int64" })
    end

    local function bool_tensor(spec)
        local values = {}
        for index = 1, #spec.values do values[index] = spec.values[index] == true end
        return sm.tensor(values, spec.shape, { device = device, dtype = "bool" })
    end

    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-9),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end

    local function expect_matrix(actual, expected, label, tolerance)
        assert(#actual == #expected, label .. " row count")
        for row = 1, #expected do
            assert(#actual[row] == #expected[row], label .. " column count")
            for column = 1, #expected[row] do
                near(actual[row][column], expected[row][column],
                    ("%s[%d,%d]"):format(label, row, column), tolerance)
            end
        end
    end

    -- Confusion matrix parity against scikit-learn/TorchMetrics semantics.
    for _, case in ipairs(fixture.confusion_cases) do
        local metric = sm.metrics.confusion_matrix(case.options)
        for index, update in ipairs(case.updates) do
            local targets = label_tensor(update.targets)
            local options = {}
            if update.mask ~= nil then options.mask = bool_tensor(update.mask) end
            if update.logits ~= nil then
                metric:update(float_tensor(update.logits), targets, options)
            else
                metric:update(label_tensor(update.predictions), targets, options)
            end
            -- Failed updates must not modify counts.
            if index == 1 then
                local before = metric:compute()
                check.fails("outside the class range", function()
                    local bad = sm.indices({ #update.targets.values + 1 }, { 1 }, { device = device })
                    local bad_target = sm.indices({ 999 }, { 1 }, { device = device })
                    -- Ensure the invalid sample is active (no ignore/mask).
                    metric:update(bad, bad_target)
                end)
                expect_matrix(metric:compute(), before, case.name .. " rollback")
            end
        end
        local expected = case.expected
        expect_matrix(metric:compute(), expected, case.name, 1e-12)
        assert(metric:reset():compute()[1][1] == 0)
    end

    -- Confusion matrix integer dtypes, float masks, and non-contiguous logits.
    local logits_fixture
    for _, case in ipairs(fixture.confusion_cases) do
        if case.name == "logits_axis" then logits_fixture = case end
    end
    local noncontiguous = float_tensor(logits_fixture.updates[1].logits):transpose(2, 3)
    assert(table.concat(noncontiguous:shape(), ",") == "2,4,3")
    local cm = sm.metrics.confusion_matrix({ num_classes = 3 })
    cm:update(noncontiguous, label_tensor(logits_fixture.updates[1].targets))
    expect_matrix(cm:compute(), logits_fixture.expected, "non-contiguous logits")

    local logits = sm.tensor({
        2.0, 0.0, 0.5,
        0.1, 0.3, 2.0,
        0.1, 0.1, 2.0,
        0.1, 2.0, 0.1,
    }, { 2, 2, 3 }, placement)
    local mask_float = sm.tensor({ 1, 0, 1, 1 }, { 2, 2 }, placement)
    local targets = sm.tensor({ 1, 3, 3, 2 }, { 2, 2 }, { device = device, dtype = "int32" })
    local cm_mask = sm.metrics.confusion_matrix({ num_classes = 3 })
    cm_mask:update(logits, targets, { mask = mask_float })
    local matrix = cm_mask:compute()
    assert(matrix[1][1] == 1 and matrix[2][2] == 1 and matrix[3][3] == 1)
    assert(matrix[1][2] == 0 and matrix[1][3] == 0)
    local column = sm.metrics.confusion_matrix({ num_classes = 3, normalize = "pred" })
    column:update(logits, targets, { mask = mask_float })
    local normalized = column:compute()
    assert(math.abs(normalized[1][1] - 1) < 1e-12 and math.abs(normalized[3][3] - 1) < 1e-12)

    -- Empty and zero-denominator normalization behavior.
    local empty_matrix = sm.metrics.confusion_matrix({ num_classes = 3, normalize = "true" })
    expect_matrix(empty_matrix:compute(), { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } }, "empty confusion")
    local partial = sm.metrics.confusion_matrix({ num_classes = 3, normalize = "true" })
    partial:update(sm.indices({ 1 }), sm.indices({ 1 }))
    local partial_matrix = partial:compute()
    near(partial_matrix[1][1], 1, "normalized present row")
    near(partial_matrix[2][1], 0, "normalized absent row")

    check.fails("confusion matrix expects predictions and integer targets", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(5, sm.indices({ 1, 2 }))
    end)
    check.fails("prediction IDs must match the target shape", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(sm.indices({ 1, 2 }, { 1, 2 }), sm.indices({ 1 }))
    end)
    check.fails("logits class count does not match num_classes", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(
            sm.zeros({ 1, 4 }, placement), sm.indices({ 1 }, { 1 }, placement))
    end)
    check.fails("metric expects predictions and integer targets", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(
            sm.indices({ 1 }), sm.tensor({ 1 }, { 1 }))
    end)
    check.fails("metric mask must be bool or float32", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(sm.indices({ 1 }), sm.indices({ 1 }),
            { mask = sm.indices({ 1 }) })
    end)
    check.fails("unknown metric update option", function()
        sm.metrics.confusion_matrix({ num_classes = 3 }):update(sm.indices({ 1 }), sm.indices({ 1 }),
            { weight = 1 })
    end)
    check.fails("num_classes must be a positive integer", function()
        sm.metrics.confusion_matrix({})
    end)
    check.fails("unknown metric option", function()
        sm.metrics.confusion_matrix({ num_classes = 3, typo = true })
    end)
    check.fails("confusion matrix normalize must be", function()
        sm.metrics.confusion_matrix({ num_classes = 3, normalize = "row" })
    end)

    -- Confusion matrix label selection preserves requested order and drops other samples.
    local selected = sm.metrics.confusion_matrix({ num_classes = 4, labels = { 3, 1 } })
    selected:update(sm.indices({ 3, 1, 2, 4, 3 }), sm.indices({ 3, 1, 1, 4, 1 }))
    expect_matrix(selected:compute(), { { 1, 0 }, { 1, 1 } }, "label subset")
    local selected_norm = sm.metrics.confusion_matrix({ num_classes = 4, labels = { 1, 3 }, normalize = "true" })
    selected_norm:update(sm.indices({ 1, 3 }), sm.indices({ 1, 1 }))
    expect_matrix(selected_norm:compute(), { { 0.5, 0.5 }, { 0, 0 } }, "label subset normalize")
    check.fails("non-empty dense array", function()
        sm.metrics.confusion_matrix({ num_classes = 4, labels = {} })
    end)
    check.fails("must be unique", function()
        sm.metrics.confusion_matrix({ num_classes = 4, labels = { 1, 1 } })
    end)
    check.fails("outside the class range", function()
        sm.metrics.confusion_matrix({ num_classes = 4, labels = { 5 } })
    end)

    -- Ranking fixture parity.
    for _, case in ipairs(fixture.ranking_cases) do
        local metric = sm.metrics[case.mode](case.options)
        for _, update in ipairs(case.batches) do
            local options = {}
            if update.mask ~= nil then options.mask = bool_tensor(update.mask) end
            metric:update(float_tensor(update.scores), label_tensor(update.targets), options)
        end
        local actual = metric:compute()
        if type(case.expected) == "table" then
            assert(type(actual) == "table" and #actual == #case.expected, case.name .. " list")
            for index = 1, #case.expected do near(actual[index], case.expected[index], case.name .. "[" .. index .. "]") end
        else
            near(actual, case.expected, case.name)
        end
        local reset_value = metric:reset():compute()
        if type(reset_value) == "number" then near(reset_value, 0, case.name .. " reset") end
    end

    -- Known documentation examples and degenerate cases.
    local ap_doc = sm.metrics.average_precision()
    ap_doc:update(sm.tensor({ 0.1, 0.4, 0.35, 0.8 }, { 4 }, { device = device }), sm.indices({ 1, 1, 2, 2 }, { 4 }, placement))
    near(ap_doc:compute(), 5 / 6, "documented average precision")
    local auc_doc = sm.metrics.roc_auc()
    auc_doc:update(sm.tensor({ 0.1, 0.4, 0.35, 0.8 }, { 4 }, { device = device }), sm.indices({ 1, 1, 2, 2 }, { 4 }, placement))
    near(auc_doc:compute(), 0.75, "documented ROC AUC")
    local multi_doc = sm.metrics.average_precision()
    multi_doc:update(sm.tensor({
        0.7, 0.2, 0.1,
        0.4, 0.3, 0.3,
        0.1, 0.8, 0.1,
        0.2, 0.3, 0.5,
        0.4, 0.4, 0.2,
        0.1, 0.2, 0.7,
    }, { 6, 3 }, placement), sm.indices({ 1, 1, 2, 2, 3, 3 }, { 6 }, placement))
    near(multi_doc:compute(), 7 / 9, "documented multiclass AP")

    local all_negative = sm.metrics.roc_auc()
    all_negative:update(sm.tensor({ 0.2, 0.8, 0.4 }, { 3 }, placement), sm.indices({ 1, 1, 1 }, { 3 }, placement))
    near(all_negative:compute(), 0, "one-class ROC AUC")
    local all_positive_ap = sm.metrics.average_precision()
    all_positive_ap:update(sm.tensor({ 0.2, 0.8, 0.4 }, { 3 }, placement), sm.indices({ 2, 2, 2 }, { 3 }, placement))
    near(all_positive_ap:compute(), 1, "all-positive AP")
    local all_negative_ap = sm.metrics.average_precision()
    all_negative_ap:update(sm.tensor({ 0.2, 0.8, 0.4 }, { 3 }, placement), sm.indices({ 1, 1, 1 }, { 3 }, placement))
    near(all_negative_ap:compute(), 0, "all-negative AP")
    near(sm.metrics.roc_auc():compute(), 0, "empty ROC AUC")
    near(sm.metrics.average_precision():compute(), 0, "empty AP")
    local none_empty = sm.metrics.roc_auc({ num_classes = 3, average = "none" })
    expect_matrix({ none_empty:compute() }, { { 0, 0, 0 } }, "empty per-class ranking")
    local list_empty = sm.metrics.roc_auc({ average = "none" })
    assert(type(list_empty:compute()) == "number" and list_empty:compute() == 0)

    -- Binary masks ignore invalid inactive labels; mask shape/dtype validation and rollback.
    local masked = sm.metrics.roc_auc()
    masked:update(sm.tensor({ 0.9, 0.1, 0.8, 0.2 }, { 4 }, placement),
        sm.indices({ 2, 1, 999, 0 }, { 4 }, placement), {
            mask = sm.tensor({ true, true, false, false }, { 4 }, { device = device, dtype = "bool" }),
        })
    near(masked:compute(), 1, "masked ranking ignores invalid labels")
    local before = masked:compute()
    check.fails("binary ranking targets must be class IDs 1 or 2", function()
        masked:update(sm.tensor({ 0.5, 0.2 }, { 2 }, placement), sm.indices({ 999, 1 }, { 2 }, placement))
    end)
    near(masked:compute(), before, "ranking rollback")
    check.fails("ranking prediction scores must be finite", function()
        sm.metrics.roc_auc():update(sm.tensor({ 0 / 0, 1 }, { 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("binary ranking targets must be class IDs 1 or 2", function()
        sm.metrics.roc_auc():update(sm.tensor({ 0.1, 0.2 }, { 2 }, placement), sm.indices({ 1, 3 }, { 2 }, placement))
    end)
    check.fails("metric mask must be bool or float32", function()
        masked:update(sm.tensor({ 0.5 }, { 1 }, placement), sm.indices({ 1 }, { 1 }, placement),
            { mask = sm.indices({ 1 }, { 1 }, placement) })
    end)
    check.fails("metric mask must be bool or float32 and match", function()
        masked:update(sm.tensor({ 0.5 }, { 1 }, placement), sm.indices({ 1 }, { 1 }, placement),
            { mask = sm.zeros({ 2 }, { device = device, dtype = "bool" }) })
    end)

    -- Multi-dimensional binary scores and non-contiguous score views.
    local rect_scores = sm.tensor({ 0.9, 0.1, 0.2, 0.8 }, { 2, 2 }, placement)
    local rect_targets = sm.tensor({ 2, 1, 1, 2 }, { 2, 2 }, { device = device, dtype = "int32" })
    local rect_metric = sm.metrics.roc_auc()
    rect_metric:update(rect_scores:transpose(1, 2), rect_targets:transpose(1, 2))
    local flat_metric = sm.metrics.roc_auc()
    flat_metric:update(sm.tensor({ 0.9, 0.2, 0.1, 0.8 }, { 4 }, placement), sm.indices({ 2, 1, 1, 2 }, { 4 }, placement))
    near(rect_metric:compute(), flat_metric:compute(), "rectangular binary view")

    -- Multiclass softmax option, class axis, format changes, and max_fpr rules.
    local logits = sm.tensor({
        2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0, 1.0, 1.0,
    }, { 3, 3 }, placement)
    local middle_targets = sm.indices({ 1, 2, 3 }, { 3 }, placement)
    local forced = sm.metrics.roc_auc({ from_logits = true, average = "macro" })
    forced:update(logits, middle_targets)
    local auto = sm.metrics.roc_auc({ average = "macro" })
    auto:update(logits, middle_targets)
    near(forced:compute(), auto:compute(), "auto logits detection")
    local raw = sm.metrics.roc_auc({ from_logits = false, average = "macro" })
    raw:update(logits, middle_targets)
    assert(math.abs(forced:compute() - raw:compute()) > 1e-6, "from_logits=false should use raw scores")
    check.fails("ranking input format changed between updates", function()
        forced:update(sm.tensor({ 0.1, 0.9 }, { 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("positive_label applies only to binary ranking metrics", function()
        local metric = sm.metrics.roc_auc({ positive_label = 1 })
        metric:update(logits, middle_targets)
    end)
    check.fails("ranking class count changed between updates", function()
        local metric = sm.metrics.roc_auc()
        metric:update(logits, middle_targets)
        metric:update(sm.zeros({ 2, 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("ranking target class ID is outside the class range", function()
        local metric = sm.metrics.roc_auc()
        metric:update(logits, sm.indices({ 1, 2, 4 }, { 3 }, placement))
    end)

    -- Partial AUC: max_fpr is binary-only and validates range; max_fpr=1 matches full AUC.
    local base_scores = sm.tensor({ 0.9, 0.7, 0.6, 0.4, 0.3, 0.1 }, { 6 }, placement)
    local base_targets = sm.indices({ 2, 1, 2, 1, 2, 1 }, { 6 }, placement)
    local full_auc = sm.metrics.roc_auc()
    full_auc:update(base_scores, base_targets)
    local unit_partial = sm.metrics.roc_auc({ max_fpr = 1 })
    unit_partial:update(base_scores, base_targets)
    near(unit_partial:compute(), full_auc:compute(), "max_fpr=1")
    local partial = sm.metrics.roc_auc({ max_fpr = 0.5 })
    partial:update(base_scores, base_targets)
    assert(partial:compute() < 1 and partial:compute() > 0)
    check.fails("max_fpr is only supported by roc_auc", function()
        sm.metrics.average_precision({ max_fpr = 0.5 })
    end)
    check.fails("ranking max_fpr must be in (0, 1]", function()
        sm.metrics.roc_auc({ max_fpr = 0 })
    end)
    check.fails("ranking max_fpr must be in (0, 1]", function()
        sm.metrics.roc_auc({ max_fpr = 1.5 })
    end)
    check.fails("max_fpr is only supported for binary ROC AUC", function()
        local metric = sm.metrics.roc_auc({ max_fpr = 0.5 })
        metric:update(sm.tensor({ 0.8, 0.1, 0.1, 0.2, 0.7, 0.1 }, { 2, 3 }, placement),
            sm.indices({ 1, 2 }, { 2 }, placement))
    end)

    -- Constructor and update validation.
    check.fails("unknown metric option", function()
        sm.metrics.roc_auc({ typo = true })
    end)
    check.fails("num_classes must be a positive integer", function()
        sm.metrics.roc_auc({ num_classes = 0 })
    end)
    check.fails("num_classes must be at least 2", function()
        sm.metrics.roc_auc({ num_classes = 1 })
    end)
    check.fails("ranking metric average must be", function()
        sm.metrics.roc_auc({ average = "samples" })
    end)
    check.fails("positive_label must be a positive integer", function()
        sm.metrics.roc_auc({ positive_label = 0 })
    end)
    check.fails("positive_label must be 1 or 2", function()
        sm.metrics.roc_auc({ positive_label = 3 })
    end)
    check.fails("ranking from_logits must be a nil or boolean", function()
        sm.metrics.roc_auc({ from_logits = 1 })
    end)
    check.fails("ranking metric expects floating-point prediction scores", function()
        sm.metrics.roc_auc():update(sm.indices({ 1, 2 }), sm.indices({ 1, 2 }))
    end)
    check.fails("metric expects ranking integer targets", function()
        sm.metrics.roc_auc():update(sm.tensor({ 0.1, 0.9 }), sm.tensor({ 0.1, 0.9 }))
    end)
    check.fails("binary ranking scores must match the target shape", function()
        sm.metrics.roc_auc():update(sm.tensor({ 0.1, 0.2, 0.3 }, { 3 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("binary ranking scores require num_classes = 2", function()
        sm.metrics.roc_auc({ num_classes = 3 }):update(sm.tensor({ 0.1, 0.9 }), sm.indices({ 1, 2 }))
    end)
    check.fails("unknown metric update option", function()
        sm.metrics.roc_auc():update(sm.tensor({ 0.1, 0.9 }, { 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement),
            { weights = 1 })
    end)

    -- Multiclass one-vs-one and micro-averaged ranking metrics.
    for _, case in ipairs(extension_fixture.cases) do
        local metric = sm.metrics[case.metric](case.options)
        local scores = sm.tensor(case.values, case.shape, { device = device, dtype = "float32" })
        local targets = sm.indices(case.labels, { #case.labels }, placement)
        local update_options = nil
        if case.weights then
            update_options = { sample_weight = sm.tensor(case.weights, { #case.weights },
                { device = device, dtype = "float32" }) }
        end
        metric:update(scores, targets, update_options)
        local actual = metric:compute()
        near(actual, case.expected, case.name, 1e-6)
        -- Streaming update across two batches preserves OVO/micro result.
        local split = math.floor(#case.labels / 2)
        local second_start = split + 1
        local function slice_rows(first_row, last_row)
            local values = {}
            local width = case.shape[2]
            for row = first_row, last_row do
                for column = 1, width do values[#values + 1] = case.values[(row - 1) * width + column] end
            end
            return values, { last_row - first_row + 1, width }
        end
        local streamed = sm.metrics[case.metric](case.options)
        local values1, shape1 = slice_rows(1, split)
        local values2, shape2 = slice_rows(second_start, #case.labels)
        local function slice_list(list, first_value, last_value)
            local out = {}
            for index = first_value, last_value do out[#out + 1] = list[index] end
            return out
        end
        local options1 = case.weights and { sample_weight = sm.tensor(slice_list(case.weights, 1, split),
            { split }, { device = device, dtype = "float32" }) } or nil
        local count2 = #case.labels - split
        local options2 = case.weights and { sample_weight = sm.tensor(slice_list(case.weights, second_start, #case.weights),
            { count2 }, { device = device, dtype = "float32" }) } or nil
        streamed:update(sm.tensor(values1, shape1, { device = device, dtype = "float32" }),
            sm.indices(slice_list(case.labels, 1, split), { split }, placement), options1)
        streamed:update(sm.tensor(values2, shape2, { device = device, dtype = "float32" }),
            sm.indices(slice_list(case.labels, second_start, #case.labels), { count2 }, placement), options2)
        near(streamed:compute(), case.expected, case.name .. " stream", 1e-6)
    end
    check.fails("ranking metric average must be macro, weighted, micro, or none", function()
        sm.metrics.roc_auc({ average = "samples" })
    end)
    check.fails("multi_class is not supported by curve metrics", function()
        sm.metrics.roc_curve({ multi_class = "ovr" })
    end)
    check.fails("multi_class = \"ovo\" is only supported by roc_auc", function()
        sm.metrics.average_precision({ multi_class = "ovo" })
    end)
    check.fails("average must be macro or weighted when multi_class = \"ovo\"", function()
        sm.metrics.roc_auc({ multi_class = "ovo", average = "none" })
    end)
    check.fails("average must be macro or weighted when multi_class = \"ovo\"", function()
        sm.metrics.roc_auc({ multi_class = "ovo", average = "micro" })
    end)
    check.fails("ranking multi_class must be ovr or ovo", function()
        sm.metrics.roc_auc({ multi_class = "auto" })
    end)
    check.fails("multi_class applies only to multiclass ranking metrics", function()
        sm.metrics.roc_auc({ multi_class = "ovr" }):update(
            sm.tensor({ 0.1, 0.9 }, { 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("micro averaging requires multiclass class-axis ranking scores", function()
        sm.metrics.roc_auc({ average = "micro" }):update(
            sm.tensor({ 0.1, 0.9 }, { 2 }, placement), sm.indices({ 1, 2 }, { 2 }, placement))
    end)
    check.fails("sample_weight is not supported with multi_class = \"ovo\"", function()
        sm.metrics.roc_auc({ num_classes = 3, multi_class = "ovo" }):update(
            sm.tensor({ 0.6, 0.3, 0.1, 0.1, 0.2, 0.7 }, { 2, 3 }, placement),
            sm.indices({ 1, 2 }, { 2 }, placement),
            { sample_weight = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float32" }) })
    end)
    do
        local placement = { device = device, dtype = "float64" }
        local targets = sm.tensor({ 3, 2, 1, 0, 2, 1 }, { 2, 3 }, placement)
        local scores = sm.tensor({ 0.1, 0.9, 0.4, 0.8, 0.1, 0.2 }, { 2, 3 }, placement)
        local function near(actual, expected, label)
            assert(math.abs(actual - expected) <= 1e-9, ("%s: %.12g vs %.12g"):format(label, actual, expected))
        end
        near(sm.metrics.ndcg():update(scores, targets):compute(), 0.7437048629267515, "ndcg all")
        near(sm.metrics.ndcg_score({ k = 2 }):update(scores, targets):compute(), 0.4285660740369103, "ndcg k2")
        local streamed = sm.metrics.ndcg()
        streamed:update(scores:select(1, 1):reshape({ 1, 3 }), targets:select(1, 1):reshape({ 1, 3 }))
        streamed:update(scores:select(1, 2):reshape({ 1, 3 }), targets:select(1, 2):reshape({ 1, 3 }))
        near(streamed:compute(), 0.7437048629267515, "ndcg stream")
        near(sm.metrics.ndcg():update(
            sm.tensor({ 0.5, 0.5, 0.1, 0, 0, 0 }, { 2, 3 }, placement),
            sm.tensor({ 2, 1, 0, 0, 0, 0 }, { 2, 3 }, placement)):compute(),
            0.46492967496305, "ndcg ties")
        near(sm.metrics.ndcg():update(sm.ones({ 1, 3 }, placement), sm.zeros({ 1, 3 }, placement)):compute(),
            0, "ndcg zero relevance")
        local mask = sm.tensor({ true, true, true, false, false, false }, { 2, 3 }, { device = device, dtype = "bool" })
        near(sm.metrics.ndcg():update(scores, targets, { mask = mask }):compute(),
            0.43375174628471863, "ndcg mask")
        local weights = sm.tensor({ 3, 1 }, { 2 }, placement)
        near(sm.metrics.ndcg():update(scores, targets, { sample_weight = weights }):compute(),
            0.8056041777480943, "ndcg sample_weight")
        local reset = sm.metrics.ndcg():update(scores, targets)
        assert(reset:reset() == reset and reset:compute() == 0)
        check.fails("unknown metric option: extra", function() sm.metrics.ndcg({ extra = 1 }) end)
        check.fails("ndcg k must be a positive integer", function() sm.metrics.ndcg({ k = 0 }) end)
        check.fails("must have the same shape", function()
            sm.metrics.ndcg():update(scores, sm.tensor({ 1, 2 }, { 2 }, placement))
        end)
        check.fails("ndcg expects floating-point prediction scores", function()
            sm.metrics.ndcg():update(sm.indices({ 1, 2 }, { 1, 2 }, { device = device, dtype = "int64" }), targets:select(1, 1):reshape({ 1, 3 }))
        end)
        check.fails("ndcg targets must be finite and non-negative", function()
            sm.metrics.ndcg():update(scores, sm.tensor({ -1, 2, 3, 0, 1, 2 }, { 2, 3 }, placement))
        end)
        check.fails("ndcg prediction scores must be finite", function()
            sm.metrics.ndcg():update(sm.tensor({ 0 / 0, 2, 3, 0, 1, 2 }, { 2, 3 }, placement), targets)
        end)
        check.fails("sample_weight must match leading target dimensions", function()
            sm.metrics.ndcg():update(scores, targets, { sample_weight = sm.tensor({ 1, 2, 3 }, { 3 }, placement) })
        end)
        check.fails("ndcg sample_weight must be finite and non-negative", function()
            sm.metrics.ndcg():update(scores, targets, { sample_weight = sm.tensor({ 1, -1 }, { 2 }, placement) })
        end)
        check.fails("unknown metric update option: extra", function()
            sm.metrics.ndcg():update(scores, targets, { extra = true })
        end)
    end
    do
        local placement = { device = device, dtype = "float64" }
        local targets = sm.tensor({ 3, 2, 1, 0, 2, 1 }, { 2, 3 }, placement)
        local scores = sm.tensor({ 0.1, 0.9, 0.4, 0.8, 0.1, 0.2 }, { 2, 3 }, placement)
        local function near(actual, expected, label)
            assert(math.abs(actual - expected) <= 1e-9, ("%s: %.12g vs %.12g"):format(label, actual, expected))
        end
        near(sm.metrics.dcg():update(scores, targets):compute(), 2.8809297535714578, "dcg all")
        near(sm.metrics.dcg_score({ k = 2 }):update(scores, targets):compute(), 1.6309297535714573, "dcg k2")
        near(sm.metrics.dcg():update(scores, targets, {
            sample_weight = sm.tensor({ 3, 1 }, { 2 }, placement),
        }):compute(), 3.5059297535714578, "dcg weights")
        near(sm.metrics.dcg():update(
            sm.tensor({ 0.5, 0.5, 0.1, 0, 0, 0 }, { 2, 3 }, placement),
            sm.tensor({ 2, 1, 0, 0, 0, 0 }, { 2, 3 }, placement)):compute(),
            1.2231973151785929, "dcg ties")
        local mask = sm.tensor({ true, true, true, false, false, false }, { 2, 3 }, { device = device, dtype = "bool" })
        near(sm.metrics.dcg():update(scores, targets, { mask = mask }):compute(),
            2.065464876785729, "dcg mask")
        local reset = sm.metrics.dcg():update(scores, targets)
        assert(reset:reset() == reset and reset:compute() == 0)
        check.fails("dcg k must be a positive integer", function() sm.metrics.dcg({ k = 0 }) end)
        check.fails("dcg expects floating-point prediction scores", function()
            sm.metrics.dcg():update(sm.indices({ 1, 2 }, { 1, 2 }, { device = device, dtype = "int64" }),
                targets:select(1, 1):reshape({ 1, 3 }))
        end)
        check.fails("dcg targets must be finite and non-negative", function()
            sm.metrics.dcg():update(scores, sm.tensor({ -1, 2, 3, 0, 1, 2 }, { 2, 3 }, placement))
        end)
    end
    print("PASS " .. device .. " confusion matrix, ROC AUC, average precision, NDCG/DCG, OVO/micro, streaming, masks, and validation")
end
