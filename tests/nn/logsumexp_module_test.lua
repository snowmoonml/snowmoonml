-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ 0, 0, 1, 2 }, { 2, 2 })
local module = sm.nn.LogSumExp(2)
local expected = sm.logsumexp(values, 2, false)
check.tensor(module(values), expected:shape(), expected:reshape({ 2 }):to_table(), 1e-6)
local full = sm.nn.LogSumExp()(values)
assert(math.abs(full:get() - math.log(2 + math.exp(1) + math.exp(2))) < 1e-5)
local grad = sm.grad(function(value) return sm.nn.LogSumExp(2)(value):sum() end)(values)
assert(grad:isfinite():all():get())
check.fails("dimension out of range", function() sm.nn.LogSumExp(3)(values) end)
print("PASS LogSumExp module")
