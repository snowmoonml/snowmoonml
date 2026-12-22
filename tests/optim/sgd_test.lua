-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local a, b = sm.tensor({ 2 }):requires_grad_(), sm.tensor({ 10 }):requires_grad_()
local update = sm.optim.SGD({ a, a, b }, { lr = 0.25 })
local loss = (a * 3):sum()
loss:backward()
update:step()
check.tensor(a, { 1 }, { 1.25 })
assert(a:version() == 1 and b:version() == 0)
update:zero_grad()
assert(a.grad == nil)
update:step()
assert(a:version() == 1)

a.grad, b.grad = sm.tensor({ 1 }), sm.tensor({ 1, 2 })
check.fails("gradient shape", function() update:step() end)
assert(a:version() == 1 and b:version() == 0)
check.fails("finite non-negative", function() sm.optim.SGD({ a }, { lr = -1 }) end)
