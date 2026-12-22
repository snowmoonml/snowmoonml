-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("pow", { 1, 2, 3 }, { 2 }, { 1, 4, 9 })
check.gradient(sm.pow, { sm.tensor({ 0.5, 1.5, 2 }), sm.tensor({ 0.5, 2, 3 }) })
local base = sm.tensor({ -2, 0 }):requires_grad_()
sm.pow(base, 2):sum():backward()
check.tensor(base.grad, { 2 }, { -4, 0 })
base:zero_grad()
sm.pow(base, 0):sum():backward()
check.tensor(base.grad, { 2 }, { 0, 0 })
