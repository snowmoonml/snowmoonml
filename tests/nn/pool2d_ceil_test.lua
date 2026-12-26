-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = {}
for index = 1, 25 do values[index] = index end
local image = sm.tensor(values, { 1, 5, 5, 1 })
local max_pool = sm.nn.MaxPool2d(2, { stride = 2, ceil_mode = true })
assert(max_pool.ceil_mode == true)
check.tensor(max_pool(image), { 1, 3, 3, 1 },
    { 7, 9, 10, 17, 19, 20, 22, 24, 25 }, 0)
local avg_pool = sm.nn.AvgPool2d(2, { stride = 2, ceil_mode = true })
check.tensor(avg_pool(image), { 1, 3, 3, 1 },
    { 4, 6, 7.5, 14, 16, 17.5, 21.5, 23.5, 25 }, 1e-6)
local excluded = sm.nn.AvgPool2d(2, { stride = 2, ceil_mode = true, count_include_pad = false })
check.tensor(excluded(image), { 1, 3, 3, 1 },
    { 4, 6, 7.5, 14, 16, 17.5, 21.5, 23.5, 25 }, 1e-6)
local padded = sm.nn.AvgPool2d(2, { stride = 2, padding = 1, ceil_mode = true })
assert(padded(image):shape()[2] == 3 and padded(image):shape()[3] == 3)
local grad = sm.grad(function(value) return avg_pool(value):sum() end)(image)
assert(grad:shape()[1] == 1 and grad:shape()[2] == 5 and grad:shape()[3] == 5)
local g = grad:to_table({ flat = true })
assert(math.abs(g[1] - 0.25) < 1e-6 and math.abs(g[5] - 0.5) < 1e-6
    and math.abs(g[13] - 0.25) < 1e-6 and math.abs(g[25] - 1) < 1e-6)
local bf = max_pool(image:cast("bfloat16"))
assert(bf:dtype() == "bfloat16")
check.tensor(bf:cast("float32"), { 1, 3, 3, 1 },
    { 7, 9, 10, 17, 19, 20, 22, 24, 25 }, 0)
check.fails("ceil_mode must be a boolean", function() sm.nn.MaxPool2d(2, { ceil_mode = 1 }) end)
check.fails("ceil_mode must be a boolean", function() sm.nn.AvgPool2d(2, { ceil_mode = "yes" }) end)
local nested = sm.grad(function(value)
    return sm.grad(function(inner) return avg_pool(inner):sum() end)(value):sum()
end)(image:requires_grad_(true))
assert(nested:shape()[1] == 1 and nested:shape()[2] == 5 and nested:shape()[3] == 5
    and nested:abs():max():get() == 0, "ceil-mode average pooling higher-order derivative was nonzero")
print("PASS MaxPool2d/AvgPool2d ceil_mode shapes, values, padding, gradients, BF16, and validation")
