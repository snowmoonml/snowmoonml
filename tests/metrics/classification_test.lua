-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local topk_fixture = require("tests.fixtures.metrics_topk")

return function(device)
    local function logits(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function ids(values, shape, dtype)
        return sm.indices(values, shape, { device = device, dtype = dtype })
    end
    local accuracy = sm.metrics.accuracy{ top_k = 2, axis = 1, ignore_index = -100 }
    assert(accuracy:compute() == 0)
    local scores = logits({ 3, 2, 1, 1, 3, 2, 4, 1, 2, 0, 0, 0 }, { 4, 3 })
    local targets = ids({ 2, 1, 3, -100 })
    accuracy:update(scores:transpose(1, 2), targets)
    assert(accuracy:compute() == 2 / 3)
    accuracy:update(logits({ 0, 0, 0, 0, 0, 0 }, { 3, 2 }), ids({ 1, 999 }, nil, "int32"), {
        mask = sm.tensor({ true, false }, nil, { device = device, dtype = "bool" }),
    })
    assert(accuracy:compute() == 3 / 4)
    check.fails("outside the class range", function() accuracy:update(scores:transpose(1, 2), ids({ 1, 2, 999, 3 })) end)
    assert(accuracy:compute() == 3 / 4)
    check.fails("class count", function() accuracy:update(logits({ 1, 2 }, { 2, 1 }), ids({ 1 })) end)
    assert(accuracy:reset():compute() == 0)
    assert(sm.metrics.accuracy():update(logits({ 0, 2, 1 }), ids({ 2 }, {})):compute() == 1)

    local predictions = ids({ 1, 1, 2, 2, 3, 3 }, { 2, 3 }, "int32"):transpose(1, 2)
    local labels = ids({ 1, 1, 1, 2, 2, 3 }, { 2, 3 }):transpose(1, 2)
    local per_class = sm.metrics.iou{ num_classes = 4, average = "none" }
    per_class:update(predictions:slice(1, 1, 2), labels:slice(1, 1, 2))
    per_class:update(predictions:slice(1, 3, 3), labels:slice(1, 3, 3))
    local result = per_class:compute()
    assert(result[1] == 2 / 3 and result[2] == 1 / 3 and result[3] == 1 / 2 and result[4] == 0)
    local macro = sm.metrics.iou{ num_classes = 4 }
    local micro = sm.metrics.iou{ num_classes = 4, average = "micro", ignore_index = 0 }
    assert(macro:update(predictions, labels):compute() == 0.5)
    assert(micro:update(predictions, labels):compute() == 0.5)
    local mask = logits({ 0, 1 })
    assert(micro:update(ids({ 999, 3 }), ids({ 2, 0 }), { mask = mask }):compute() == 0.5)
    check.fails("outside the class range", function() micro:update(ids({ 999 }), ids({ 1 })) end)
    assert(micro:compute() == 0.5)
    assert(macro:reset():update(ids({}), ids({})):compute() == 0)

    -- Precision, recall, and F1 share per-class counts with IoU.
    local metric_predictions = ids({ 1, 2, 2, 3, 1 })
    local metric_targets = ids({ 1, 1, 2, 2, 2 })
    local expected = {
        precision = { { 0.5, 0.5, 0 }, 1 / 3, 0.4 },
        recall = { { 0.5, 1 / 3, 0 }, 5 / 18, 0.4 },
        f1 = { { 0.5, 0.4, 0 }, 0.3, 0.4 },
    }
    local function near(actual, wanted, label)
        assert(math.abs(actual - wanted) < 1e-6,
            ("%s expected %.9g, got %.9g"):format(label, wanted, actual))
    end
    for _, name in ipairs({ "precision", "recall", "f1" }) do
        local per_class = sm.metrics[name]{ num_classes = 3, average = "none" }
        per_class:update(metric_predictions:slice(1, 1, 2), metric_targets:slice(1, 1, 2))
        per_class:update(metric_predictions:slice(1, 3, 5), metric_targets:slice(1, 3, 5))
        local values = per_class:compute()
        for index = 1, 3 do near(values[index], expected[name][1][index], name .. " class " .. index) end
        local macro_metric = sm.metrics[name]{ num_classes = 3 }
        local micro_metric = sm.metrics[name]{ num_classes = 3, average = "micro" }
        macro_metric:update(metric_predictions, metric_targets)
        micro_metric:update(metric_predictions, metric_targets)
        near(macro_metric:compute(), expected[name][2], name .. " macro")
        near(micro_metric:compute(), expected[name][3], name .. " micro")

        local masked = sm.metrics[name]{ num_classes = 3, average = "none" }
        masked:update(metric_predictions, metric_targets, {
            mask = sm.tensor({ true, false, true, true, true }, nil, { device = device, dtype = "bool" }),
        })
        local masked_values = masked:compute()
        local expected_masked = name == "precision" and { 0.5, 1, 0 }
            or (name == "recall" and { 1, 1 / 3, 0 } or { 2 / 3, 0.5, 0 })
        for index = 1, 3 do near(masked_values[index], expected_masked[index], name .. " masked class " .. index) end

        local rollback = sm.metrics[name]{ num_classes = 3 }
        rollback:update(metric_predictions, metric_targets)
        local before = rollback:compute()
        check.fails("outside the class range", function() rollback:update(ids({ 999 }), ids({ 1 })) end)
        assert(rollback:compute() == before, name .. " failed update changed its counts")
        local reset = sm.metrics[name]{ num_classes = 3, average = "none" }
        reset:update(metric_predictions, metric_targets)
        local empty = reset:reset():compute()
        assert(#empty == 3 and empty[1] == 0 and empty[2] == 0 and empty[3] == 0)
        check.fails("num_classes must be a positive integer", function() sm.metrics[name]() end)
        if name == "precision" or name == "recall" then
            local topk = sm.metrics[name]{ num_classes = 3, top_k = 2, average = "none" }
            topk:update(logits({ 5, 3, 1, 1, 4, 2, 0, 2, 5 }, { 3, 3 }), ids({ 1, 2, 3 }))
            assert(#topk:compute() == 3)
        else
            check.fails("unknown metric option: top_k", function()
                sm.metrics[name]{ num_classes = 3, top_k = 2 }
            end)
        end
    end

    -- Top-k precision and recall follow TorchMetrics multiclass one-hot top-k
    -- counting and Keras micro definitions.
    for _, case in ipairs(topk_fixture.cases) do
        local scores = logits(case.logits, { #case.labels, case.num_classes })
        local targets = ids(case.labels)
        for _, name in ipairs({ "precision", "recall" }) do
            for _, average in ipairs({ "none", "macro", "micro" }) do
                local metric = sm.metrics[name]{ num_classes = case.num_classes,
                    top_k = case.top_k, average = average }
                metric:update(scores, targets)
                local actual = metric:compute()
                local expected = case[name][average]
                if average == "none" then
                    assert(type(actual) == "table" and #actual == #expected)
                    for class = 1, #expected do
                        near(actual[class], expected[class], case.name .. " " .. name .. " class " .. class)
                    end
                else
                    near(actual, expected, case.name .. " " .. name .. " " .. average)
                end
            end
        end
    end
    local topk_axis = sm.metrics.precision{ num_classes = 4, top_k = 2, axis = 1 }
    topk_axis:update(logits({
        0.9,0.1,0.3,0.6,
        0.5,0.2,0.1,0.7,
        0.1,0.8,0.2,0.5,
        -0.2,0.4,0.9,0.3,
    }, { 4, 4 }):transpose(1, 2), ids({ 1, 3, 4, 2 }))
    local direct_precision = sm.metrics.precision{ num_classes = 4, top_k = 2 }
    direct_precision:update(logits({
        0.9,0.1,0.3,0.6,
        0.5,0.2,0.1,0.7,
        0.1,0.8,0.2,0.5,
        -0.2,0.4,0.9,0.3,
    }, { 4, 4 }), ids({ 1, 3, 4, 2 }))
    near(topk_axis:compute(), direct_precision:compute(), "top_k transposed axis")
    local topk_mask = sm.metrics.recall{ num_classes = 3, top_k = 2, average = "micro" }
    topk_mask:update(logits({ 5,3,1, 0,0,0, 0,2,5 }, { 3, 3 }), ids({ 1, 999, 3 }), {
        mask = sm.tensor({ true, false, true }, nil, { device = device, dtype = "bool" }),
    })
    near(topk_mask:compute(), 1, "top_k recall mask")
    check.fails("top_k > 1 requires logits", function()
        sm.metrics.precision{ num_classes = 3, top_k = 2 }:update(ids({ 1 }), ids({ 1 }))
    end)
    check.fails("top_k exceeds num_classes", function()
        sm.metrics.recall{ num_classes = 3, top_k = 4 }
    end)
    check.fails("top_k must be a positive integer", function()
        sm.metrics.precision{ num_classes = 3, top_k = 0 }
    end)
    local rollback_topk = sm.metrics.recall{ num_classes = 3, top_k = 2 }
    rollback_topk:update(logits({ 5,3,1, 1,4,2, 0,2,5 }, { 3, 3 }), ids({ 1, 2, 3 }))
    local before_topk = rollback_topk:compute()
    check.fails("outside the class range", function()
        rollback_topk:update(logits({ 5,3,1 }, { 1, 3 }), ids({ 999 }))
    end)
    assert(rollback_topk:compute() == before_topk, "top_k rollback")
    check.fails("num_classes must be a positive integer", function()
        sm.metrics.precision{ num_classes = 0 }
    end)
    check.fails("metric average must be macro, micro, or none", function()
        sm.metrics.f1{ num_classes = 2, average = "weighted" }
    end)
    local logits_metric = sm.metrics.f1{ num_classes = 3, average = "none" }
    logits_metric:update(logits({ 3, 1, 0, 0, 2, 1, 1, 0, 3 }, { 3, 3 }), ids({ 1, 2, 2 }))
    local logits_values = logits_metric:compute()
    near(logits_values[1], 1, "logits F1 class 1")
    near(logits_values[2], 2 / 3, "logits F1 class 2")
    assert(logits_values[3] == 0)
    print("PASS " .. device .. " streaming accuracy, IoU, precision, recall, and F1 with masks, partial batches, and exact counts")
end
