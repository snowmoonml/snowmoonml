-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function ids(values)
    return sm.indices(values, { #values })
end
local y1 = ids({ 1, 2, 3, 1, 2, 3, 1, 2, 3 })
local y2 = ids({ 1, 1, 2, 2, 3, 3, 1, 2, 3 })
local expected = { none = 1 / 3, linear = 0.5, quadratic = 2 / 3 }
for mode, value in pairs(expected) do
    local metric = sm.metrics.cohen_kappa({ num_classes = 3, weights = mode })
    metric:update(y1, y2)
    assert(math.abs(metric:compute() - value) < 1e-12, "cohen_kappa " .. mode)
    local split = sm.metrics.cohen_kappa({ num_classes = 3, weights = mode })
    split:update(y1:slice(1, 1, 4), y2:slice(1, 1, 4))
    split:update(y1:slice(1, 5, 9), y2:slice(1, 5, 9))
    assert(math.abs(split:compute() - value) < 1e-12, "cohen_kappa streaming " .. mode)
end
local explicit_none = sm.metrics.cohen_kappa({ num_classes = 3, weights = "none" })
explicit_none:update(y1, y2)
assert(math.abs(explicit_none:compute() - 1 / 3) < 1e-12)
assert(explicit_none:reset():compute() == 0)
check.fails("weights must be none, linear, or quadratic", function()
    sm.metrics.cohen_kappa({ num_classes = 3, weights = "ordinal" })
end)
check.fails("num_classes must be a positive exact integer", function()
    sm.metrics.cohen_kappa({ num_classes = 0, weights = "linear" })
end)
print("PASS weighted Cohen's kappa none/linear/quadratic, streaming, reset, and validation")
