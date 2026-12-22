-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local a = sm.tensor({ 0, 1000, -math.huge, math.huge })
local b = sm.tensor({ -20, 1000, -math.huge, math.huge })
local result = sm.logaddexp(a, b)
assert(math.abs(result:get(1) - math.exp(-20)) < 1e-15)
check.tensor(result:slice(1, 2, 4), { 3 }, { 1000 + math.log(2), -math.huge, math.huge }, 4e-5)
assert(a:logaddexp(0 / 0):isnan():all():get())

local left = sm.tensor({ -2, 3 }, { 2, 1 })
local right = sm.tensor({ 1, 0, 4 }, { 1, 3 })
check.gradient(sm.logaddexp, { left, right })
local x = sm.tensor({ 1e20 }):requires_grad_()
local y = sm.tensor({ 1e20 }):requires_grad_()
sm.logaddexp(x, y):sum():backward()
check.tensor(x.grad, { 1 }, { 0.5 })
check.tensor(y.grad, { 1 }, { 0.5 })
