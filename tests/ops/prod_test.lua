-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { requires_grad = true })
assert(math.abs(sm.prod(values):get() - 720) < 1e-6)
check.tensor(sm.prod(values, 2), { 2 }, { 6, 120 }, 0)
check.tensor(values:prod(1), { 3 }, { 4, 10, 18 }, 0)
check.tensor(sm.prod(values, -1, true), { 2, 1 }, { 6, 120 }, 0)
check.tensor(values:prod(2, true), { 2, 1 }, { 6, 120 }, 0)
check.tensor(sm.prod(sm.tensor({ 1, 2, 3 }, { 3 }), 1, true), { 1 }, { 6 }, 0)
local empty = sm.zeros({ 2, 0 }, { dtype = "float32" })
check.tensor(sm.prod(empty, 2), { 2 }, { 1, 1 }, 0)
local bf = sm.cast(sm.tensor({ 1.5, 2, 3 }, { 3 }), "bfloat16")
local bf_product = sm.prod(bf)
assert(bf_product:dtype() == "bfloat16")
local grad = sm.grad(function(x) return sm.prod(x, 2):sum() end)(values)
assert(grad:shape()[1] == 2 and grad:shape()[2] == 3)
check.fails("axis must be an exact integer", function() sm.prod(values, 1.5) end)
check.fails("out of range", function() sm.prod(values, 4) end)
print("PASS prod full/axis/keepdim/method, empty, BF16, gradients, validation")
