-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ -8, -2, -5, -4 }, { 2, 2 })
check.tensor(sm.max(x), {}, { -2 })
check.tensor(x:max(2, true), { 2, 1 }, { -2, -4 })
check.tensor(x:transpose(1, 2):max(2), { 2 }, { -5, -2 })
check.tensor(sm.tensor({}, { 2, 0 }):max(1), { 0 }, {})
check.fails("non-empty reduction", function() sm.max(sm.tensor({})) end)
local nan = sm.tensor({ 1, 0/0, 2 }):max():get()
assert(nan ~= nan)
check.gradient(function(a) return a:max(2) end, { x })
check.gradient(sm.max, { x })
local tied = sm.tensor({ 2, 2, 1 }):requires_grad_()
tied:max():backward()
check.tensor(tied.grad, { 3 }, { 0.5, 0.5, 0 })
