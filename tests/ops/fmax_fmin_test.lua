-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local a = sm.tensor({ 1, 5, 3, 0 / 0 }, { 4 })
local b = sm.tensor({ 2, 4, 3, 7 }, { 4 })
local maximum = sm.fmax(a, b)
check.tensor(maximum, { 4 }, { 2, 5, 3, 7 }, 0)
local minimum = sm.fmin(a, b)
check.tensor(minimum, { 4 }, { 1, 4, 3, 7 }, 0)
check.tensor(a:fmax(b), { 4 }, { 2, 5, 3, 7 }, 0)
check.tensor(a:fmin(b), { 4 }, { 1, 4, 3, 7 }, 0)
local c = sm.tensor({ 1, 2 }, { 2 })
local d = sm.tensor({ 3, 0 }, { 2 })
local max_inplace = c * 1
assert(max_inplace:fmax_(d) == max_inplace)
check.tensor(max_inplace, { 2 }, { 3, 2 }, 0)
local min_inplace = c * 1
assert(sm.fmin_(min_inplace, d) == min_inplace)
check.tensor(min_inplace, { 2 }, { 1, 0 }, 0)
local ng = sm.tensor({ 0 / 0, 1 }, { 2 })
local finite = sm.tensor({ 2, 3 }, { 2 })
check.tensor(sm.fmin(ng, finite), { 2 }, { 2, 1 }, 0)
check.gradient(sm.fmax, { sm.tensor({ 1, 5 }), sm.tensor({ 2, 4 }) })
check.gradient(sm.fmin, { sm.tensor({ 1, 5 }), sm.tensor({ 2, 4 }) })
local ga, gb = sm.grad(function(x, y) return sm.fmax(x, y):sum() end,
    { argnums = { 1, 2 } })(a, b)
check.tensor(ga, { 4 }, { 0, 1, 0.5, 0 }, 0)
check.tensor(gb, { 4 }, { 1, 0, 0.5, 1 }, 0)
check.fails("does not support integer tensors", function()
    sm.fmax(sm.indices({ 1, 2 }, { 2 }), sm.indices({ 2, 1 }, { 2 }))
end)
print("PASS fmax/fmin in-place/out-of-place, NaN handling, gradients, validation")
