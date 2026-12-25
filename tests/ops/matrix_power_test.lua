-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function t(values, shape, dtype)
    return sm.tensor(values, shape, { dtype = dtype or "float64" })
end
local a = t({ 1, 1, 0, 1 }, { 2, 2 })
check.tensor(sm.linalg.matrix_power(a, 0), { 2, 2 }, { 1, 0, 0, 1 }, 1e-12)
check.tensor(sm.linalg.matrix_power(a, 1), { 2, 2 }, { 1, 1, 0, 1 }, 1e-12)
check.tensor(sm.linalg.matrix_power(a, 3), { 2, 2 }, { 1, 3, 0, 1 }, 1e-12)
check.tensor(sm.linalg.matrix_power(a, -1), { 2, 2 }, { 1, -1, 0, 1 }, 1e-12)
check.tensor(sm.linalg.matrix_power(a, -2), { 2, 2 }, { 1, -2, 0, 1 }, 1e-12)
local batched = t({ 1, 1, 0, 1, 2, 0, 0, 2 }, { 2, 2, 2 })
local p = sm.linalg.matrix_power(batched, 2)
assert(p:shape()[1] == 2 and p:shape()[2] == 2 and p:shape()[3] == 2)
check.tensor(p:select(1, 1), { 2, 2 }, { 1, 2, 0, 1 }, 1e-12)
check.tensor(p:select(1, 2), { 2, 2 }, { 4, 0, 0, 4 }, 1e-12)
local grad = sm.grad(function(x) return sm.linalg.matrix_power(x, 3):sum() end)(a)
assert(grad:shape()[1] == 2 and grad:cast("float32"):isfinite():all():get())
local f32 = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = "float32" })
check.tensor(sm.linalg.matrix_power(f32, 2), { 2, 2 }, { 7, 10, 15, 22 }, 1e-4)
check.fails("square matrix", function() sm.linalg.matrix_power(t({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }), 2) end)
check.fails("exact integer", function() sm.linalg.matrix_power(a, 1.5) end)
check.fails("singular", function() sm.linalg.matrix_power(t({ 1, 2, 2, 4 }, { 2, 2 }), -1) end)
print("PASS linalg.matrix_power positive/zero/negative/batched/dtype/gradients/validation")
