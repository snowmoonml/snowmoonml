-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.tensor(sm.eq(sm.tensor({ 0.1, 0.2, 0.1 }), 0.1), { 3 }, { 1, 0, 1 })
assert(sm.eq(0/0, 0/0):get() == 0)
local x = sm.tensor({ 1, 2 }):requires_grad_()
assert(not sm.eq(x, 1):requires_grad())
