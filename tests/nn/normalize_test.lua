-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ 3, 4, -3, 4 }, { 2, 2 })
check.tensor(sm.nn.normalize(values), { 2, 2 }, { 0.6, 0.8, -0.6, 0.8 }, 1e-6)
check.tensor(sm.nn.normalize(values, { p = 1 }), { 2, 2 }, { 3 / 7, 4 / 7, -3 / 7, 4 / 7 }, 1e-6)
check.tensor(sm.nn.normalize(values, { p = math.huge }), { 2, 2 }, { 0.75, 1, -0.75, 1 }, 1e-6)
check.tensor(sm.nn.normalize(values, { p = 3 }), { 2, 2 }, {
    3 / (91 ^ (1 / 3)), 4 / (91 ^ (1 / 3)), -3 / (91 ^ (1 / 3)), 4 / (91 ^ (1 / 3)),
}, 1e-6)
local axis = sm.nn.normalize(values, { axis = -2 })
assert((axis:sum(1, false):pow(2):sum():get() - 4) < 1e-5)
local module = sm.nn.Normalize({ p = 2 })
check.tensor(module(values), { 2, 2 }, { 0.6, 0.8, -0.6, 0.8 }, 1e-6)
local zero = sm.nn.normalize(sm.tensor({ 0, 0 }, { 2 }), { epsilon = 1e-6 })
check.tensor(zero, { 2 }, { 0, 0 }, 0)
local grad = sm.grad(function(value) return sm.nn.normalize(value):sum() end)(values)
assert(grad:shape()[1] == 2 and grad:isfinite():all():get())
local bf = sm.nn.normalize(values:cast("bfloat16"))
assert(bf:dtype() == "bfloat16" and bf:isfinite():all():get())
check.fails("unknown normalize option", function() sm.nn.normalize(values, { extra = 1 }) end)
check.fails("p must be positive", function() sm.nn.normalize(values, { p = 0 }) end)
check.fails("axis is out of range", function() sm.nn.normalize(values, { axis = 3 }) end)
check.fails("epsilon must be finite", function() sm.nn.normalize(values, { epsilon = -1 }) end)
print("PASS nn.normalize and Normalize module")
