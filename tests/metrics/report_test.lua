-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_report")

return function(device)
    local placement = { device = device }
    local function ids(values, shape)
        return sm.indices(values, shape or { #values }, placement)
    end
    local function floats(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-9),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end
    local function compare(actual, expected, name)
        near(actual.accuracy, expected.accuracy, name .. ".accuracy")
        assert(#actual.classes == #expected.classes, name .. ".classes length")
        for index = 1, #expected.classes do
            local got, want = actual.classes[index], expected.classes[index]
            assert(got.class_id == want.class_id, name .. ".classes[" .. index .. "].id")
            near(got.precision, want.precision, name .. ".classes[" .. index .. "].precision")
            near(got.recall, want.recall, name .. ".classes[" .. index .. "].recall")
            near(got.f1, want.f1, name .. ".classes[" .. index .. "].f1")
            near(got.support, want.support, name .. ".classes[" .. index .. "].support")
        end
        for _, average in ipairs({ "macro", "weighted", "micro" }) do
            for _, field in ipairs({ "precision", "recall", "f1" }) do
                near(actual[average][field], expected[average][field], name .. "." .. average .. "." .. field)
            end
        end
    end
    local function slice(values, first_index, last_index)
        local result = {}
        for index = first_index, last_index do result[#result + 1] = values[index] end
        return result
    end

    for _, case in ipairs(fixture.cases) do
        local metric = sm.metrics.classification_report(case.options)
        local update_options = nil
        if case.weights then
            update_options = { sample_weight = floats(case.weights) }
        end
        metric:update(ids(case.predictions), ids(case.targets), update_options)
        compare(metric:compute(), case.expected, case.name)
        -- Streaming split and mask/ignore combination.
        local streamed = sm.metrics.classification_report(case.options)
        local mid = math.floor(#case.targets / 2)
        local count2 = #case.targets - mid
        local function split_options(first_index, last_index)
            if not case.weights then return nil end
            return { sample_weight = floats(slice(case.weights, first_index, last_index)) }
        end
        streamed:update(ids(slice(case.predictions, 1, mid)), ids(slice(case.targets, 1, mid)),
            split_options(1, mid))
        streamed:update(ids(slice(case.predictions, mid + 1, #case.predictions)),
            ids(slice(case.targets, mid + 1, #case.targets)), split_options(mid + 1, #case.targets))
        compare(streamed:compute(), case.expected, case.name .. ".stream")
        local empty = metric:reset():compute()
        near(empty.accuracy, 0, case.name .. ".reset accuracy")
        for index = 1, #empty.classes do
            near(empty.classes[index].precision, 0, case.name .. ".reset precision")
            near(empty.classes[index].recall, 0, case.name .. ".reset recall")
            near(empty.classes[index].f1, 0, case.name .. ".reset f1")
            near(empty.classes[index].support, 0, case.name .. ".reset support")
        end
    end
    -- Logits and axis handling match explicit integer predictions; masks/zero weights skip bad labels.
    local logits = floats({ 3, 1, 0, 0, 2, 1, 1, 0, 3, 0, 3, 1 }, { 4, 3 })
    local targets = ids({ 1, 2, 3, 1 })
    local report_metric = sm.metrics.classification_report({ num_classes = 3 })
    report_metric:update(logits, targets)
    local reported = report_metric:compute()
    near(reported.accuracy, 0.75, "report logits accuracy")
    near(reported.classes[1].precision, 1, "report logits class1 precision")
    near(reported.classes[3].recall, 1, "report logits class3 recall")
    local masked = sm.metrics.classification_report({ num_classes = 3, ignore_index = 0 })
    masked:update(ids({ 2, 1, 3, 1 }), ids({ 1, 999, 3, 0 }), {
        sample_weight = floats({ 0, 100, 2, 5 }),
        mask = sm.tensor({ true, false, true, true }, { 4 }, { device = device, dtype = "bool" }),
    })
    local masked_report = masked:compute()
    near(masked_report.accuracy, 1, "report mask/zero/ignore accuracy")
    near(masked_report.classes[3].support, 2, "report mask/zero/ignore support")
    local fractional = sm.metrics.classification_report({ num_classes = 2 })
    fractional:update(ids({ 1, 2, 2 }), ids({ 1, 1, 2 }), { sample_weight = floats({ 0.25, 0.5, 1.25 }) })
    local fractional_report = fractional:compute()
    near(fractional_report.accuracy, (0.25 + 1.25) / 2, "report fractional accuracy")
    near(fractional_report.classes[1].support, 0.75, "report fractional support")

    local before = fractional:compute()
    check.fails("metric target or predicted ID is outside the class range", function()
        fractional:update(ids({ 1 }, { 1 }), ids({ 9 }, { 1 }), { sample_weight = floats({ 1 }, { 1 }) })
    end)
    near(fractional:compute().accuracy, before.accuracy, "report rollback")
    check.fails("unknown metric option: typo", function()
        sm.metrics.classification_report({ num_classes = 2, typo = true })
    end)
    check.fails("num_classes must be a positive integer", function()
        sm.metrics.classification_report({})
    end)
    check.fails("classification_report num_classes must be at least 2", function()
        sm.metrics.classification_report({ num_classes = 1 })
    end)
    check.fails("classification_report labels must be non-empty", function()
        sm.metrics.classification_report({ num_classes = 3, labels = {} })
    end)
    check.fails("classification_report labels must be unique", function()
        sm.metrics.classification_report({ num_classes = 3, labels = { 1, 1 } })
    end)
    check.fails("classification_report label ID is outside the class range", function()
        sm.metrics.classification_report({ num_classes = 3, labels = { 4 } })
    end)
    check.fails("unknown metric update option: weight", function()
        fractional:update(ids({ 1 }, { 1 }), ids({ 1 }, { 1 }), { weight = 1 })
    end)
    check.fails("metric sample_weight must be finite and non-negative", function()
        fractional:update(ids({ 1 }, { 1 }), ids({ 1 }, { 1 }), { sample_weight = floats({ -1 }, { 1 }) })
    end)
    print("PASS " .. device .. " classification report per-class and micro/macro/weighted summaries")
end
