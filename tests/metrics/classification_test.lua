-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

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
    print("PASS " .. device .. " streaming accuracy and IoU with ties, masks, partial batches, and exact counts")
end
