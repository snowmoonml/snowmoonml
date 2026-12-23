-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_standard")
local curve_fixture = require("tests.fixtures.metrics_calibration_curve")
local classwise_fixture = require("tests.fixtures.metrics_classwise")

return function(device)
    local placement = { device = device }
    local function ids(values, shape)
        return sm.indices(values, shape, placement)
    end
    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-9),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end
    local function float(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end

    -- Balanced accuracy fixture, adjusted variants, streaming, logits, masks, and ignore_index.
    for _, case in ipairs(fixture.balanced_cases) do
        local classes = 3
        local metric = sm.metrics.balanced_accuracy({ num_classes = classes })
        local middle = math.floor(#case.labels / 2)
        local first_labels, first_preds = {}, {}
        local second_labels, second_preds = {}, {}
        for index = 1, middle do
            first_labels[index], first_preds[index] = case.labels[index], case.predictions[index]
        end
        for index = middle + 1, #case.labels do
            second_labels[#second_labels + 1] = case.labels[index]
            second_preds[#second_preds + 1] = case.predictions[index]
        end
        metric:update(ids(first_preds), ids(first_labels))
        metric:update(ids(second_preds), ids(second_labels))
        near(metric:compute(), case.expected, "balanced_accuracy " .. case.name)
        local adjusted = sm.metrics.balanced_accuracy({ num_classes = classes, adjusted = true })
        adjusted:update(ids(case.predictions), ids(case.labels))
        near(adjusted:compute(), case.adjusted_expected, "balanced_accuracy adjusted " .. case.name)
        assert(metric:reset():compute() == 0)
    end

    local ba_logits = sm.metrics.balanced_accuracy({ num_classes = 3, axis = 1 })
    local logits = float({
        4, 1, 0,
        0, 3, 0,
        0, 1, 4,
        2, 1, 0,
        0, 3, 0,
    }, { 5, 3 })
    local labels = ids({ 1, 2, 3, 1, 2 })
    ba_logits:update(logits:transpose(1, 2), labels)
    near(ba_logits:compute(), 1, "balanced_accuracy logits axis")
    local ba_mask = sm.metrics.balanced_accuracy({ num_classes = 3, ignore_index = 0 })
    ba_mask:update(ids({ 1, 999, 2, 3 }), ids({ 1, 0, 2, 3 }), {
        mask = sm.tensor({ true, false, true, true }, nil, { device = device, dtype = "bool" }),
    })
    near(ba_mask:compute(), 1, "balanced_accuracy mask/ignore")
    local ba_single = sm.metrics.balanced_accuracy({ num_classes = 3, adjusted = true })
    ba_single:update(ids({ 1, 1 }), ids({ 1, 1 }))
    near(ba_single:compute(), 0, "balanced_accuracy adjusted single class")

    -- Matthews correlation coefficient fixture and alias.
    for _, case in ipairs(fixture.mcc_cases) do
        local metric = sm.metrics.mcc({ num_classes = 3 })
        local middle = math.floor(#case.labels / 2)
        local first_labels, first_preds, second_labels, second_preds = {}, {}, {}, {}
        for index = 1, middle do
            first_labels[index], first_preds[index] = case.labels[index], case.predictions[index]
        end
        for index = middle + 1, #case.labels do
            second_labels[#second_labels + 1] = case.labels[index]
            second_preds[#second_preds + 1] = case.predictions[index]
        end
        metric:update(ids(first_preds), ids(first_labels))
        metric:update(ids(second_preds), ids(second_labels))
        near(metric:compute(), case.expected, "mcc " .. case.name)
        local alias = sm.metrics.matthews_corrcoef({ num_classes = 3 })
        alias:update(ids(case.predictions), ids(case.labels))
        near(alias:compute(), case.expected, "matthews_corrcoef alias " .. case.name)
        assert(metric:reset():compute() == 0)
    end
    local mcc_logits = sm.metrics.mcc({ num_classes = 3, axis = 1 })
    local mcc_scores = float({
        4, 1, 0,
        0, 3, 0,
        0, 1, 4,
        2, 1, 0,
    }, { 4, 3 })
    mcc_logits:update(mcc_scores:transpose(1, 2), ids({ 1, 2, 3, 1 }))
    near(mcc_logits:compute(), 1, "mcc perfect logits axis")
    local mcc_mask = sm.metrics.mcc({ num_classes = 3, ignore_index = 0 })
    mcc_mask:update(ids({ 1, 999, 1 }), ids({ 1, 0, 1 }), {
        mask = sm.tensor({ true, false, true }, nil, { device = device, dtype = "bool" }),
    })
    near(mcc_mask:compute(), 0, "mcc zero denominator")

    -- Calibration error fixture in all norms, streaming, and auto/explicit logits.
    for _, case in ipairs(fixture.calibration_cases) do
        for _, norm in ipairs({ "l1", "l2", "max" }) do
            local options = {}
            for key, value in pairs(case.options) do options[key] = value end
            options.norm = norm
            local metric = sm.metrics.calibration_error(options)
            local middle = math.floor(#case.labels / 2)
            local class_count = case.options.num_classes or 1
            local function slice_scores(first_label, last_label)
                local values = {}
                for label = first_label, last_label do
                    for class = 1, class_count do
                        values[#values + 1] = case.scores[(label - 1) * class_count + class]
                    end
                end
                return values
            end
            local function slice_labels(first_label, last_label)
                local values = {}
                for index = first_label, last_label do values[#values + 1] = case.labels[index] end
                return values
            end
            local first_shape = #case.shape == 1 and { middle } or { middle, class_count }
            metric:update(float(slice_scores(1, middle), first_shape), ids(slice_labels(1, middle)))
            local rest = #case.labels - middle
            local second_shape = #case.shape == 1 and { rest } or { rest, class_count }
            metric:update(float(slice_scores(middle + 1, #case.labels), second_shape),
                ids(slice_labels(middle + 1, #case.labels)))
            near(metric:compute(), case.expected[norm], "calibration " .. case.name .. " " .. norm, 2e-5)
            assert(metric:reset():compute() == 0)
        end
        -- Logits conversion produces the same result (binary sigmoid / multiclass softmax).
        local logits_values = {}
        if #case.shape == 1 then
            for index = 1, #case.scores do
                local p = case.scores[index]
                logits_values[index] = math.log(p / (1 - p))
            end
        else
            for index = 1, #case.scores do logits_values[index] = math.log(case.scores[index]) end
        end
        local logit_options = { num_classes = case.options.num_classes, n_bins = case.options.n_bins,
            norm = "l1" }
        local logit_metric = sm.metrics.calibration_error(logit_options)
        logit_metric:update(float(logits_values, case.shape), ids(case.labels))
        near(logit_metric:compute(), case.expected.l1, "calibration " .. case.name .. " auto logits", 5e-4)
        logit_options.from_logits = true
        local explicit_metric = sm.metrics.calibration_error(logit_options)
        explicit_metric:update(float(logits_values, case.shape), ids(case.labels))
        near(explicit_metric:compute(), case.expected.l1, "calibration " .. case.name .. " explicit logits", 5e-4)
    end
    local binary_positive_one = sm.metrics.calibration_error({ n_bins = 2, from_logits = false,
        positive_label = 1 })
    binary_positive_one:update(float({ 0.25, 0.25, 0.55, 0.75, 0.75 }, { 5 }), ids({ 1, 1, 2, 2, 2 }))
    near(binary_positive_one:compute(), 0.71, "calibration positive_label=1", 1e-6)
    local calibration_mask = sm.metrics.calibration_error({ num_classes = 3, n_bins = 3,
        from_logits = false })
    calibration_mask:update(float({
        0.25, 0.20, 0.55,
        0.55, 0.05, 0.40,
        0.10, 0.30, 0.60,
        0.90, 0.05, 0.05,
        0.98, 0.01, 0.01,
    }, { 5, 3 }), ids({ 1, 2, 3, 1, 1 }), {
        mask = sm.tensor({ true, true, true, true, false }, nil, { device = device, dtype = "bool" }),
    })
    near(calibration_mask:compute(), 0.2, "calibration mask", 2e-5)

    -- Calibration reliability curves (uniform/quantile).
    local function compare_curve(actual, expected, label)
        for _, field in ipairs({ "prob_true", "prob_pred" }) do
            assert(type(actual[field]) == "table" and #actual[field] == #expected[field],
                label .. " " .. field .. " length")
            for index = 1, #expected[field] do
                near(actual[field][index], expected[field][index], label .. " " .. field .. "[" .. index .. "]", 2e-5)
            end
        end
    end
    for _, case in ipairs(curve_fixture.cases) do
        local metric = sm.metrics.calibration_curve(case.options)
        local middle = math.floor(#case.labels / 2)
        local function slice(values, first_index, last_index)
            local result = {}
            for index = first_index, last_index do result[#result + 1] = values[index] end
            return result
        end
        metric:update(float(slice(case.probabilities, 1, middle), { middle }),
            ids(slice(case.labels, 1, middle)))
        local remaining = #case.labels - middle
        metric:update(float(slice(case.probabilities, middle + 1, #case.probabilities), { remaining }),
            ids(slice(case.labels, middle + 1, #case.labels)))
        compare_curve(metric:compute(), case.expected, "calibration_curve " .. case.name)
        assert(metric:reset():compute().prob_true[1] == nil)
    end
    local curve_logits = sm.metrics.calibration_curve({ n_bins = 3, from_logits = true })
    local probabilities = { 0.1, 0.2, 0.3, 0.4, 0.65, 0.7, 0.8, 0.9, 1.0 }
    local logits_values = {}
    for index = 1, 8 do logits_values[index] = math.log(probabilities[index] / (1 - probabilities[index])) end
    logits_values[9] = 20
    curve_logits:update(float(logits_values, { 9 }), ids({ 1, 1, 1, 1, 2, 2, 2, 2, 2 }))
    compare_curve(curve_logits:compute(), curve_fixture.cases[1].expected, "calibration_curve logits")
    local auto_curve = sm.metrics.calibration_curve({ n_bins = 3 })
    auto_curve:update(float(logits_values, { 9 }), ids({ 1, 1, 1, 1, 2, 2, 2, 2, 2 }))
    compare_curve(auto_curve:compute(), curve_fixture.cases[1].expected, "calibration_curve auto logits")
    local masked_curve = sm.metrics.calibration_curve({ n_bins = 3, from_logits = false, ignore_index = 0 })
    masked_curve:update(float({ 0.1, 0.2, 0.3, 0.4, 0.65, 0.7, 0.8, 0.9, 1.0, 0.5 }, { 10 }),
        ids({ 1, 1, 1, 1, 2, 2, 2, 2, 2, 0 }))
    compare_curve(masked_curve:compute(), curve_fixture.cases[1].expected, "calibration_curve ignore")

    -- Classwise calibration error (per-class binary ECE/MCE/RMSE average).
    for _, case in ipairs(classwise_fixture.cases) do
        for _, norm in ipairs({ "l1", "l2", "max" }) do
            for _, average in ipairs({ "none", "macro" }) do
                local options = { num_classes = case.options.num_classes, n_bins = case.options.n_bins,
                    norm = norm, from_logits = false, average = average }
                local metric = sm.metrics.classwise_calibration_error(options)
                local middle = math.floor(#case.labels / 2)
                local classes = case.options.num_classes
                local function slice_scores(first_row, last_row)
                    local values = {}
                    for row = first_row, last_row do
                        for class = 1, classes do
                            values[#values + 1] = case.probabilities[(row - 1) * classes + class]
                        end
                    end
                    return values
                end
                local first_labels = {}
                for index = 1, middle do first_labels[index] = case.labels[index] end
                metric:update(float(slice_scores(1, middle), { middle, classes }), ids(first_labels))
                local remaining = #case.labels - middle
                local second_labels = {}
                for index = middle + 1, #case.labels do
                    second_labels[#second_labels + 1] = case.labels[index]
                end
                metric:update(float(slice_scores(middle + 1, #case.labels), { remaining, classes }),
                    ids(second_labels))
                local expected = case.expected[norm][average]
                if average == "none" then
                    local actual = metric:compute()
                    assert(type(actual) == "table" and #actual == #expected)
                    for class = 1, #expected do
                        near(actual[class], expected[class],
                            "classwise " .. case.name .. " " .. norm .. " class " .. class, 2e-5)
                    end
                else
                    near(metric:compute(), expected, "classwise " .. case.name .. " " .. norm .. " macro", 2e-5)
                end
                local reset_value = metric:reset():compute()
                if average == "none" then
                    assert(type(reset_value) == "table" and #reset_value == case.options.num_classes)
                    for class = 1, #reset_value do assert(reset_value[class] == 0) end
                else
                    assert(reset_value == 0)
                end
            end
        end
    end
    local classwise_case = classwise_fixture.cases[1]
    local classwise_logits_values = {}
    for index = 1, #classwise_case.probabilities do
        classwise_logits_values[index] = math.log(classwise_case.probabilities[index])
    end
    local classwise_logits = sm.metrics.classwise_calibration_error({ num_classes = 3, n_bins = 3, norm = "l1",
        average = "none" })
    classwise_logits:update(float(classwise_logits_values, classwise_case.shape), ids(classwise_case.labels))
    local classwise_auto = sm.metrics.classwise_calibration_error({ num_classes = 3, n_bins = 3, norm = "l1",
        average = "none" })
    classwise_auto:update(float(classwise_logits_values, classwise_case.shape), ids(classwise_case.labels))
    for class = 1, 3 do
        near(classwise_logits:compute()[class], classwise_case.expected.l1.none[class],
            "classwise logits explicit class " .. class, 5e-4)
        near(classwise_auto:compute()[class], classwise_case.expected.l1.none[class],
            "classwise logits auto class " .. class, 5e-4)
    end
    -- Each class component matches binary calibration_error on indicator targets.
    for class = 1, 3 do
        local scalar, binary_targets = {}, {}
        for sample = 1, #classwise_case.labels do
            scalar[sample] = classwise_case.probabilities[(sample - 1) * 3 + class]
            binary_targets[sample] = classwise_case.labels[sample] == class and 2 or 1
        end
        local binary = sm.metrics.calibration_error({ n_bins = 3, norm = "l1", from_logits = false })
        binary:update(float(scalar, { #scalar }), ids(binary_targets))
        near(classwise_logits:compute()[class], binary:compute(), "classwise/binary class " .. class, 2e-5)
    end
    local classwise_mask = sm.metrics.classwise_calibration_error({ num_classes = 3, n_bins = 3,
        norm = "l1", average = "macro" })
    classwise_mask:update(float(classwise_case.probabilities, classwise_case.shape),
        ids(classwise_case.labels))
    local classwise_before = classwise_mask:compute()
    check.fails("target class ID is outside the class range", function()
        classwise_mask:update(float({ 0.5, 0.3, 0.2 }, { 1, 3 }), ids({ 9 }))
    end)
    near(classwise_mask:compute(), classwise_before, "classwise rollback")

    -- Validation, rollback, and option contracts.
    local rollback = sm.metrics.calibration_error({ num_classes = 3, n_bins = 3, from_logits = false })
    rollback:update(float({ 0.25, 0.20, 0.55 }, { 1, 3 }), ids({ 1 }))
    local before = rollback:compute()
    check.fails("probabilities must be in [0, 1]", function()
        rollback:update(float({ 1.5, 0.2, 0.3 }, { 1, 3 }), ids({ 1 }))
    end)
    near(rollback:compute(), before, "calibration rollback")

    check.fails("num_classes is required for integer predictions", function()
        sm.metrics.balanced_accuracy():update(ids({ 1 }), ids({ 1 }))
    end)
    check.fails("metric target or predicted ID is outside the class range", function()
        sm.metrics.balanced_accuracy({ num_classes = 2 }):update(ids({ 3 }), ids({ 1 }))
    end)
    check.fails("balanced_accuracy adjusted must be a boolean", function()
        sm.metrics.balanced_accuracy({ num_classes = 2, adjusted = 1 })
    end)
    check.fails("unknown metric option: n_bins", function()
        sm.metrics.mcc({ num_classes = 2, n_bins = 2 })
    end)
    check.fails("calibration_error num_classes must be at least 2", function()
        sm.metrics.calibration_error({ num_classes = 1 })
    end)
    check.fails("n_bins must be a positive integer", function()
        sm.metrics.calibration_error({ num_classes = 2, n_bins = 0 })
    end)
    check.fails("calibration_error norm must be l1, l2, or max", function()
        sm.metrics.calibration_error({ num_classes = 2, norm = "l3" })
    end)
    check.fails("calibration_error from_logits must be a nil or boolean", function()
        sm.metrics.calibration_error({ num_classes = 2, from_logits = 1 })
    end)
    check.fails("calibration_error num_classes is required for class-axis predictions", function()
        sm.metrics.calibration_error({ n_bins = 2 }):update(float({ 0.6, 0.4 }, { 1, 2 }), ids({ 1 }))
    end)
    check.fails("calibration_error positive_label requires num_classes = 2", function()
        sm.metrics.calibration_error({ num_classes = 3, positive_label = 2 })
    end)
    check.fails("calibration_error positive_label applies only to binary calibration", function()
        sm.metrics.calibration_error({ positive_label = 2 }):update(
            float({ 0.5, 0.3, 0.2 }, { 1, 3 }), ids({ 1 }))
    end)
    check.fails("binary calibration_error requires num_classes = 2 or nil", function()
        sm.metrics.calibration_error({ num_classes = 3 }):update(float({ 0.5 }, { 1 }), ids({ 1 }))
    end)
    check.fails("calibration_error positive_label must be 1 or 2 for binary calibration", function()
        sm.metrics.calibration_error({ positive_label = 3 })
    end)
    check.fails("calibration_error expects floating-point prediction scores", function()
        sm.metrics.calibration_error({ n_bins = 2 }):update(ids({ 1 }), ids({ 1 }))
    end)
    check.fails("calibration_error predictions must be finite", function()
        sm.metrics.calibration_error({ n_bins = 2 }):update(float({ 0 / 0 }, { 1 }), ids({ 1 }))
    end)
    check.fails("binary calibration_error targets must be class IDs 1 or 2", function()
        sm.metrics.calibration_error({ n_bins = 2 }):update(float({ 0.5 }, { 1 }), ids({ 3 }))
    end)
    check.fails("calibration prediction class count does not match num_classes", function()
        sm.metrics.calibration_error({ num_classes = 3 }):update(float({ 0.5, 0.5 }, { 1, 2 }), ids({ 1 }))
    end)
    check.fails("classwise_calibration_error num_classes must be at least 2", function()
        sm.metrics.classwise_calibration_error({ num_classes = 1 })
    end)
    check.fails("classwise_calibration_error norm must be l1, l2, or max", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, norm = "l3" })
    end)
    check.fails("classwise_calibration_error average must be macro or none", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, average = "weighted" })
    end)
    check.fails("classwise_calibration_error from_logits must be a nil or boolean", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, from_logits = 1 })
    end)
    check.fails("num_classes is required", function()
        sm.metrics.classwise_calibration_error({ n_bins = 2 })
    end)
    check.fails("n_bins must be a positive integer", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, n_bins = 0 })
    end)
    check.fails("unknown metric option: positive_label", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, positive_label = 2 })
    end)
    check.fails("classwise_calibration_error predictions must add one class axis", function()
        sm.metrics.classwise_calibration_error({ num_classes = 3 }):update(float({ 0.2, 0.8 }, { 2 }), ids({ 1, 2 }))
    end)
    check.fails("calibration prediction class count does not match num_classes", function()
        sm.metrics.classwise_calibration_error({ num_classes = 3 }):update(
            float({ 0.2, 0.8 }, { 1, 2 }), ids({ 1 }))
    end)
    check.fails("classwise_calibration_error probabilities must be in [0, 1]", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2, from_logits = false }):update(
            float({ 1.5, 0.2 }, { 1, 2 }), ids({ 1 }))
    end)
    check.fails("classwise_calibration_error predictions must be finite", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2 }):update(
            float({ 0 / 0, 0.2 }, { 1, 2 }), ids({ 1 }))
    end)
    check.fails("classwise_calibration_error expects floating-point prediction scores", function()
        sm.metrics.classwise_calibration_error({ num_classes = 2 }):update(ids({ 1, 2 }), ids({ 1 }))
    end)
    check.fails("calibration_curve strategy must be uniform or quantile", function()
        sm.metrics.calibration_curve({ strategy = "adaptive" })
    end)
    check.fails("n_bins must be a positive integer", function()
        sm.metrics.calibration_curve({ n_bins = 0 })
    end)
    check.fails("calibration_curve from_logits must be a nil or boolean", function()
        sm.metrics.calibration_curve({ from_logits = 1 })
    end)
    check.fails("calibration_curve positive_label must be 1 or 2 for binary calibration", function()
        sm.metrics.calibration_curve({ positive_label = 3 })
    end)
    check.fails("calibration_curve scores must match the target shape", function()
        sm.metrics.calibration_curve():update(float({ 0.5 }, { 1 }), ids({ 1, 2 }))
    end)
    check.fails("calibration_curve predictions must be finite", function()
        sm.metrics.calibration_curve():update(float({ 0 / 0 }, { 1 }), ids({ 1 }))
    end)
    check.fails("calibration_curve targets must be class IDs 1 or 2", function()
        sm.metrics.calibration_curve():update(float({ 0.5 }, { 1 }), ids({ 3 }))
    end)
    check.fails("calibration_curve probabilities must be in [0, 1] when from_logits=false", function()
        sm.metrics.calibration_curve({ from_logits = false }):update(float({ 1.5 }, { 1 }), ids({ 1 }))
    end)
    check.fails("calibration_curve requires num_classes = 2 or nil", function()
        sm.metrics.calibration_curve({ num_classes = 3 }):update(float({ 0.5 }, { 1 }), ids({ 1 }))
    end)
    check.fails("calibration_curve expects floating-point prediction scores", function()
        sm.metrics.calibration_curve():update(ids({ 1 }), ids({ 1 }))
    end)
    check.fails("unknown metric option: axis", function()
        sm.metrics.calibration_curve({ axis = 1 })
    end)
    check.fails("weighted metric updates are not supported", function()
        sm.metrics.balanced_accuracy({ num_classes = 2 }):update(ids({ 1 }), ids({ 1 }), { weight = 1 })
    end)
    check.fails("unknown metric update option", function()
        sm.metrics.mcc({ num_classes = 2 }):update(ids({ 1 }), ids({ 1 }), { typo = true })
    end)
    if device == "cuda" then
        check.fails("metric tensors must share a device", function()
            sm.metrics.mcc({ num_classes = 2 }):update(sm.indices({ 1 }, nil, placement), sm.indices({ 1 }))
        end)
    end

    print("PASS " .. device .. " balanced accuracy, MCC, and calibration error metrics")
end
