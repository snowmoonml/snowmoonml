-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_weighted")
local ranking_fixture = require("tests.fixtures.metrics_weighted_ranking")
local standard_fixture = require("tests.fixtures.metrics_weighted_standard")

return function(device)
    local placement = { device = device }
    local function ids(values, shape)
        return sm.indices(values, shape, placement)
    end
    local function weights(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function logits(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-6),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end
    local function slice(values, first_index, last_index)
        local result = {}
        for index = first_index, last_index do result[#result + 1] = values[index] end
        return result
    end

    for _, case in ipairs(fixture.confusion_cases) do
        local metric = sm.metrics.confusion_matrix(case.options)
        local middle = math.floor(#case.labels / 2)
        metric:update(ids(slice(case.predictions, 1, middle), { middle }),
            ids(slice(case.labels, 1, middle)), { sample_weight = weights(slice(case.weights, 1, middle), { middle }) })
        metric:update(ids(slice(case.predictions, middle + 1, #case.predictions),
            { #case.predictions - middle }),
            ids(slice(case.labels, middle + 1, #case.labels)),
            { sample_weight = weights(slice(case.weights, middle + 1, #case.weights),
                { #case.weights - middle }) })
        local actual = metric:compute()
        for row = 1, #case.expected do
            for column = 1, #case.expected[row] do
                near(actual[row][column], case.expected[row][column],
                    case.name .. "[" .. row .. "," .. column .. "]")
            end
        end
        local reset_value = metric:reset():compute()
        assert(reset_value[1][1] == 0)
    end

    for _, case in ipairs(fixture.classification_cases) do
        local metric = sm.metrics[case.metric](case.options)
        local options = { sample_weight = weights(case.weights, { #case.weights }) }
        if case.mode == "logits" then
            metric:update(logits(case.logits, case.shape), ids(case.labels), options)
        else
            metric:update(ids(case.predictions), ids(case.labels), options)
        end
        local actual = metric:compute()
        if type(case.expected) == "table" then
            assert(type(actual) == "table" and #actual == #case.expected)
            for index = 1, #case.expected do
                near(actual[index], case.expected[index], case.name .. "[" .. index .. "]")
            end
        else
            near(actual, case.expected, case.name)
        end
        local reset_value = metric:reset():compute()
        if type(reset_value) == "table" then
            for index = 1, #reset_value do assert(reset_value[index] == 0) end
        else
            assert(reset_value == 0)
        end
    end

    -- Weighted ranking metrics and curves.
    for _, case in ipairs(ranking_fixture.scalar_cases) do
        local metric = sm.metrics[case.metric](case.options)
        local scores = logits(case.scores, case.shape)
        local targets = ids(case.labels)
        local sw = weights(case.weights, { #case.weights })
        if case.kind == "binary" then
            metric:update(scores, targets, { sample_weight = sw })
        else
            metric:update(scores, targets, { sample_weight = sw })
        end
        local actual = metric:compute()
        if type(case.expected) == "table" then
            assert(type(actual) == "table" and #actual == #case.expected)
            for index = 1, #case.expected do
                near(actual[index], case.expected[index], case.name .. "[" .. index .. "]", 1e-9)
            end
        else
            near(actual, case.expected, case.name, 1e-9)
        end
        -- Streaming split preserves statistics.
        local function slice_scores(first_row, last_row)
            local values = {}
            local width = case.kind == "binary" and 1 or case.shape[2]
            for row = first_row, last_row do
                for column = 1, width do
                    values[#values + 1] = case.scores[(row - 1) * width + column]
                end
            end
            return values, width
        end
        local mid = math.floor(#case.labels / 2)
        local s1, w1 = slice_scores(1, mid)
        local rem = #case.labels - mid
        local s2, w2 = slice_scores(mid + 1, #case.labels)
        -- Combine metric states by streaming both halves into one metric from scratch.
        local both = sm.metrics[case.metric](case.options)
        both:update(logits(s1, case.kind == "binary" and { mid } or { mid, case.shape[2] }),
            ids(slice(case.labels, 1, mid)), { sample_weight = weights(slice(case.weights, 1, mid), { mid }) })
        both:update(logits(s2, case.kind == "binary" and { rem } or { rem, case.shape[2] }),
            ids(slice(case.labels, mid + 1, #case.labels)),
            { sample_weight = weights(slice(case.weights, mid + 1, #case.weights), { rem }) })
        if type(case.expected) == "table" then
            for index = 1, #case.expected do
                near(both:compute()[index], case.expected[index], case.name .. " streaming[" .. index .. "]", 1e-9)
            end
        else
            near(both:compute(), case.expected, case.name .. " streaming", 1e-9)
        end
    end
    for _, case in ipairs(ranking_fixture.curve_cases) do
        local metric = sm.metrics[case.metric](case.options)
        metric:update(logits(case.scores, case.shape), ids(case.labels),
            { sample_weight = weights(case.weights, { #case.weights }) })
        local actual = metric:compute()
        local function compare_curve(got, expected, label)
            for _, field in ipairs({ "false_positive_rate", "true_positive_rate", "precision", "recall", "thresholds" }) do
                if expected[field] ~= nil then
                    assert(got[field] ~= nil and #got[field] == #expected[field], label .. " " .. field)
                    for index = 1, #expected[field] do
                        local ev = expected[field][index]
                        if ev == math.huge then
                            assert(got[field][index] == math.huge, label .. " " .. field .. " inf")
                        else
                            near(got[field][index], ev, label .. " " .. field .. "[" .. index .. "]", 1e-5)
                        end
                    end
                end
            end
        end
        if case.kind == "binary" then
            compare_curve(actual, case.expected, case.name)
        else
            assert(#actual == #case.expected)
            for class = 1, #case.expected do compare_curve(actual[class], case.expected[class], case.name .. " class " .. class) end
        end
    end
    local weighted_rank = sm.metrics.roc_auc()
    weighted_rank:update(logits({ 0.1, 0.4, 0.35, 0.8, 0.5 }, { 5 }),
        ids({ 1, 1, 2, 2, 1 }), { sample_weight = weights({ 1, 2, 0.5, 0, 3 }, { 5 }) })
    local weighted_rank_before = weighted_rank:compute()
    check.fails("binary ranking targets must be class IDs 1 or 2", function()
        weighted_rank:update(logits({ 0.1 }, { 1 }), ids({ 0 }), { sample_weight = weights({ 1 }, { 1 }) })
    end)
    near(weighted_rank:compute(), weighted_rank_before, "weighted ranking rollback")
    check.fails("unknown metric update option: weight", function()
        weighted_rank:update(logits({ 0.1 }, { 1 }), ids({ 1 }), { weight = weights({ 1 }, { 1 }) })
    end)
    check.fails("sample_weight must be finite and non-negative", function()
        weighted_rank:update(logits({ 0.1 }, { 1 }), ids({ 1 }), { sample_weight = weights({ -1 }, { 1 }) })
    end)

    -- Weighted standard metrics and calibration helpers.
    local function check_weighted_standard(cases, label)
        for _, case in ipairs(cases) do
            local metric = sm.metrics[case.metric or label](case.options)
            local sw = weights(case.weights, { #case.weights })
            if case.predictions then
                metric:update(ids(case.predictions), ids(case.labels), { sample_weight = sw })
            else
                metric:update(logits(case.values, case.shape), ids(case.labels), { sample_weight = sw })
            end
            local actual = metric:compute()
            if type(case.expected) == "table" then
                assert(type(actual) == "table" and #actual == #case.expected, case.name)
                for index = 1, #case.expected do
                    near(actual[index], case.expected[index], case.name .. "[" .. index .. "]", 1e-5)
                end
            else
                near(actual, case.expected, case.name, 1e-5)
            end
            local streamed = sm.metrics[case.metric or label](case.options)
            local mid = math.floor(#case.weights / 2)
            local function slice_values(first_value, last_value)
                if case.predictions then return slice(case.predictions, first_value, last_value) end
                local width = case.shape[2] or 1
                local out = {}
                for row = first_value, last_value do
                    for col = 1, width do out[#out + 1] = case.values[(row - 1) * width + col] end
                end
                return out
            end
            local first_n = mid
            local second_n = #case.weights - mid
            local function first_shape()
                if case.predictions then return { first_n } end
                return case.shape[2] and { first_n, case.shape[2] } or { first_n }
            end
            local function second_shape()
                if case.predictions then return { second_n } end
                return case.shape[2] and { second_n, case.shape[2] } or { second_n }
            end
            local function to_input(vals, shape)
                return case.predictions and ids(vals, shape) or logits(vals, shape)
            end
            streamed:update(to_input(slice_values(1, mid), first_shape()), ids(slice(case.labels, 1, mid)),
                { sample_weight = weights(slice(case.weights, 1, mid), { mid }) })
            streamed:update(to_input(slice_values(mid + 1, #case.weights), second_shape()),
                ids(slice(case.labels, mid + 1, #case.labels)),
                { sample_weight = weights(slice(case.weights, mid + 1, #case.weights), { second_n }) })
            local split_actual = streamed:compute()
            if type(case.expected) == "table" then
                for index = 1, #case.expected do
                    near(split_actual[index], case.expected[index], case.name .. " stream[" .. index .. "]", 1e-5)
                end
            else
                near(split_actual, case.expected, case.name .. " stream", 1e-5)
            end
        end
    end
    for _, case in ipairs(standard_fixture.balanced_cases) do
        case.metric = "balanced_accuracy"
        check_weighted_standard({ case }, "balanced_accuracy")
    end
    for _, case in ipairs(standard_fixture.mcc_cases) do
        case.metric = "mcc"
        check_weighted_standard({ case }, "mcc")
    end
    for _, case in ipairs(standard_fixture.calibration_cases) do
        case.metric = "calibration_error"
        check_weighted_standard({ case }, "calibration_error")
    end
    for _, case in ipairs(standard_fixture.classwise_cases) do
        case.metric = "classwise_calibration_error"
        check_weighted_standard({ case }, "classwise_calibration_error")
    end
    for _, case in ipairs(standard_fixture.curve_cases) do
        local curve = sm.metrics.calibration_curve(case.options)
        curve:update(logits(case.values, case.shape), ids(case.labels),
            { sample_weight = weights(case.weights, { #case.weights }) })
        local actual = curve:compute()
        for _, field in ipairs({ "prob_true", "prob_pred" }) do
            assert(#actual[field] == #case.expected[field], case.name .. " " .. field)
            for index = 1, #actual[field] do
                near(actual[field][index], case.expected[field][index],
                    case.name .. " " .. field .. "[" .. index .. "]", 1e-5)
            end
        end
    end
    local weighted_standard = sm.metrics.mcc({ num_classes = 3 })
    weighted_standard:update(ids({ 1, 2, 3 }), ids({ 1, 2, 3 }), { sample_weight = weights({ 1, 2, 3 }, { 3 }) })
    local standard_before = weighted_standard:compute()
    check.fails("sample_weight must be finite and non-negative", function()
        weighted_standard:update(ids({ 1 }), ids({ 1 }), { sample_weight = weights({ -2 }, { 1 }) })
    end)
    near(weighted_standard:compute(), standard_before, "weighted standard rollback")
    check.fails("weighted metric updates are not supported", function()
        weighted_standard:update(ids({ 1 }), ids({ 1 }), { weight = 1 })
    end)
    check.fails("unknown metric update option: typo", function()
        weighted_standard:update(ids({ 1 }), ids({ 1 }), { typo = 1 })
    end)

    -- Masks, ignore_index, zero weights, numeric weights, and rollback.
    local masked = sm.metrics.accuracy({ num_classes = 3, ignore_index = 0 })
    masked:update(ids({ 2, 1, 2, 1 }), ids({ 1, 999, 2, 0 }), {
        sample_weight = weights({ 0, 100, 3, 5 }, { 4 }),
        mask = sm.tensor({ true, false, true, true }, { 4 }, { device = device, dtype = "bool" }),
    })
    -- zero-weight first sample, masked second, ignored label 0; only sample 3 is active
    near(masked:compute(), 1, "weighted mask/zero/ignore accuracy")
    local rollback = sm.metrics.accuracy({ num_classes = 3 })
    rollback:update(ids({ 1, 2, 2 }), ids({ 1, 2, 3 }), { sample_weight = weights({ 1, 2, 1 }, { 3 }) })
    local before = rollback:compute()
    check.fails("metric target or predicted ID is outside the class range", function()
        rollback:update(ids({ 1 }), ids({ 9 }), { sample_weight = weights({ 1 }, { 1 }) })
    end)
    near(rollback:compute(), before, "weighted classification rollback")
    local int_weights = sm.metrics.accuracy({ num_classes = 2 })
    int_weights:update(ids({ 1, 2, 2 }), ids({ 1, 1, 2 }), {
        sample_weight = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device, dtype = "int64" }),
    })
    near(int_weights:compute(), (1 + 3) / 6, "integer sample_weight")

    check.fails("unknown metric update option: weight", function()
        masked:update(ids({ 1 }), ids({ 1 }), { weight = weights({ 1 }, { 1 }) })
    end)
    check.fails("sample_weight must be a numeric tensor matching the target shape and device", function()
        masked:update(ids({ 1 }), ids({ 1 }), { sample_weight = weights({ 1, 2 }, { 2 }) })
    end)
    check.fails("sample_weight must be a numeric tensor matching the target shape and device", function()
        masked:update(ids({ 1 }), ids({ 1 }), { sample_weight = sm.tensor({ true }, { 1 }, { device = device, dtype = "bool" }) })
    end)
    check.fails("sample_weight must be finite and non-negative", function()
        masked:update(ids({ 1 }), ids({ 1 }), { sample_weight = weights({ -1 }, { 1 }) })
    end)
    check.fails("sample_weight must be finite and non-negative", function()
        masked:update(ids({ 1 }), ids({ 1 }), { sample_weight = weights({ 0 / 0 }, { 1 }) })
    end)
    if device == "cuda" then
        check.fails("sample_weight must be a numeric tensor matching the target shape and device", function()
            masked:update(ids({ 1 }), ids({ 1 }), { sample_weight = sm.tensor({ 1 }, { 1 }) })
        end)
    end

    print("PASS " .. device .. " weighted confusion, classification, standard, calibration, and ranking metrics")
end
