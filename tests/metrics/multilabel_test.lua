-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_multilabel")

return function(device)
    local placement = { device = device }
    local function ids(values, shape)
        if #shape == 1 then return sm.indices(values, shape, placement) end
        return sm.indices(values, shape, placement)
    end
    local function bools(values, shape)
        local converted = {}
        for index = 1, #values do converted[index] = values[index] == 1 or values[index] == true end
        return sm.tensor(converted, shape, { device = device, dtype = "bool" })
    end
    local function floats(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-6),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end
    local function compare(actual, expected, label)
        if type(expected) == "table" then
            assert(type(actual) == "table" and #actual == #expected, label)
            for index = 1, #expected do near(actual[index], expected[index], label .. "[" .. index .. "]") end
        else
            near(actual, expected, label)
        end
    end
    local function prefix_shape(shape)
        local out = {}
        for index = 1, #shape - 1 do out[index] = shape[index] end
        return out
    end
    local function make_input(values, shape, kind)
        if kind == "bool" then return bools(values, shape) end
        if kind == "float" then return floats(values, shape) end
        return ids(values, shape)
    end
    local function slice(values, first_index, last_index)
        local out = {}
        for index = first_index, last_index do out[#out + 1] = values[index] end
        return out
    end

    for _, case in ipairs(fixture.cases) do
        local metric = sm.metrics[case.metric](case.options)
        local prediction = make_input(case.predictions, case.target_shape, case.prediction_kind)
        local target = make_input(case.targets, case.target_shape, case.target_kind)
        local update_options = nil
        if case.weights or case.mask then
            update_options = {}
            if case.weights then
                update_options.sample_weight = floats(case.weights, prefix_shape(case.target_shape))
            end
            if case.mask then
                update_options.mask = sm.tensor(case.mask, case.target_shape,
                    { device = device, dtype = "bool" })
            end
        end
        metric:update(prediction, target, update_options)
        compare(metric:compute(), case.expected, case.name)
        -- Streaming split along the first sample dimension for 2D cases.
        if #case.target_shape == 2 then
            local rows = case.target_shape[1]
            local labels = case.target_shape[2]
            local split = math.floor(rows / 2)
            local second = rows - split
            local function rows_of(list, first_row, count)
                local out = {}
                for index = 1, count * labels do out[index] = list[(first_row - 1) * labels + index] end
                return out
            end
            local streamed = sm.metrics[case.metric](case.options)
            local function split_options(first_row, count)
                if not case.weights and not case.mask then return nil end
                local out = {}
                if case.weights then out.sample_weight = floats(slice(case.weights, first_row, first_row + count - 1), { count }) end
                if case.mask then
                    out.mask = sm.tensor(slice(case.mask, (first_row - 1) * labels + 1, (first_row + count - 1) * labels),
                        { count, labels }, { device = device, dtype = "bool" })
                end
                return out
            end
            local p1 = rows_of(case.predictions, 1, split)
            local t1 = rows_of(case.targets, 1, split)
            streamed:update(make_input(p1, { split, labels }, case.prediction_kind),
                make_input(t1, { split, labels }, case.target_kind), split_options(1, split))
            local p2 = rows_of(case.predictions, split + 1, second)
            local t2 = rows_of(case.targets, split + 1, second)
            streamed:update(make_input(p2, { second, labels }, case.prediction_kind),
                make_input(t2, { second, labels }, case.target_kind), split_options(split + 1, second))
            compare(streamed:compute(), case.expected, case.name .. ".stream")
        end
        local reset_value = metric:reset():compute()
        if type(reset_value) == "table" then
            for index = 1, #reset_value do near(reset_value[index], 0, case.name .. ".reset[" .. index .. "]") end
        else
            near(reset_value, 0, case.name .. ".reset")
        end
    end

    -- Threshold, auto-logit, bool indicator, and sample average details.
    local threshold_metric = sm.metrics.multilabel_precision({ num_labels = 2, average = "none", threshold = 0.5, from_logits = false })
    threshold_metric:update(floats({ 0.5, 0.51, 0.6, 0.4 }, { 2, 2 }), ids({ 1, 0, 1, 1 }, { 2, 2 }))
    local threshold_values = threshold_metric:compute()
    near(threshold_values[1], 1, "strict threshold label 1")
    near(threshold_values[2], 0, "strict threshold label 2")
    local empty = sm.metrics.multilabel_f1({ num_labels = 3, average = "none" })
    local empty_values = empty:compute()
    for index = 1, 3 do near(empty_values[index], 0, "empty multilabel none") end
    near(sm.metrics.multilabel_accuracy({ num_labels = 3 }):compute(), 0, "empty multilabel scalar")

    local rollback = sm.metrics.multilabel_accuracy({ num_labels = 2 })
    rollback:update(ids({ 1, 0, 1, 1 }, { 2, 2 }), ids({ 1, 0, 1, 1 }, { 2, 2 }))
    local before = rollback:compute()
    check.fails("multilabel targets must contain only 0 and 1", function()
        rollback:update(ids({ 1, 0 }, { 1, 2 }), ids({ 2, 0 }, { 1, 2 }))
    end)
    near(rollback:compute(), before, "multilabel rollback target")
    check.fails("multilabel indicator predictions must contain only 0 and 1", function()
        rollback:update(ids({ 2, 0 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    near(rollback:compute(), before, "multilabel rollback prediction")
    check.fails("multilabel sample_weight must be a numeric tensor matching the target sample shape and device", function()
        rollback:update(ids({ 1, 0 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }), { sample_weight = floats({ 1 }, { 1, 1 }) })
    end)
    check.fails("metric sample_weight must be finite and non-negative", function()
        rollback:update(ids({ 1, 0 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }), { sample_weight = floats({ -1 }, { 1 }) })
    end)
    near(rollback:compute(), before, "multilabel rollback weights")

    check.fails("unknown metric option: typo", function()
        sm.metrics.multilabel_f1({ num_labels = 2, typo = true })
    end)
    check.fails("num_labels must be a positive integer", function()
        sm.metrics.multilabel_f1({})
    end)
    check.fails("num_labels must be a positive integer", function()
        sm.metrics.multilabel_f1({ num_labels = 0 })
    end)
    check.fails("multilabel threshold must be a number in [0, 1]", function()
        sm.metrics.multilabel_f1({ num_labels = 2, threshold = 1.1 })
    end)
    check.fails("multilabel from_logits must be nil or boolean", function()
        sm.metrics.multilabel_f1({ num_labels = 2, from_logits = "yes" })
    end)
    check.fails("multilabel_accuracy average must be micro, macro, weighted, or none", function()
        sm.metrics.multilabel_accuracy({ num_labels = 2, average = "samples" })
    end)
    check.fails("multilabel metric average must be micro, macro, weighted, samples, or none", function()
        sm.metrics.multilabel_precision({ num_labels = 2, average = "binary" })
    end)
    check.fails("multilabel targets must have a sample prefix and a trailing label axis", function()
        sm.metrics.multilabel_f1({ num_labels = 2 }):update(ids({ 1, 0 }, { 2 }), ids({ 1, 0 }, { 2 }))
    end)
    check.fails("multilabel predictions must match the target shape", function()
        sm.metrics.multilabel_f1({ num_labels = 2 }):update(ids({ 1, 0 }, { 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("multilabel target label axis must equal num_labels", function()
        sm.metrics.multilabel_f1({ num_labels = 3 }):update(ids({ 1, 0 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("multilabel metric expects integer or bool indicator targets", function()
        sm.metrics.multilabel_f1({ num_labels = 2 }):update(ids({ 1, 0 }, { 1, 2 }), floats({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("multilabel prediction scores must be finite", function()
        sm.metrics.multilabel_f1({ num_labels = 2, from_logits = true }):update(
            floats({ 0 / 0, 0.5 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("multilabel probabilities must be in [0, 1] when from_logits=false", function()
        sm.metrics.multilabel_f1({ num_labels = 2, from_logits = false }):update(
            floats({ 1.2, 0.5 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("multilabel from_logits requires floating-point predictions", function()
        sm.metrics.multilabel_f1({ num_labels = 2, from_logits = true }):update(
            ids({ 1, 0 }, { 1, 2 }), ids({ 1, 0 }, { 1, 2 }))
    end)
    check.fails("unknown metric update option: weight", function()
        sm.metrics.multilabel_f1({ num_labels = 2 }):update(ids({ 1, 0 }, { 1, 2 }),
            ids({ 1, 0 }, { 1, 2 }), { weight = 1 })
    end)
    if device == "cuda" then
        check.fails("metric tensors must share a device", function()
            local metric = sm.metrics.multilabel_f1({ num_labels = 2 })
            metric:update(ids({ 1, 0 }, { 1, 2 }), sm.indices({ 1, 0 }, { 1, 2 }))
        end)
    end
    print("PASS " .. device .. " multilabel indicator accuracy, precision, recall, F1, IoU, masks, and weights")
end
