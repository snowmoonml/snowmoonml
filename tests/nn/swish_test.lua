-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ -2, 0, 1.5, 3 }, { 2, 2 })
local expected = sm.nn.silu(input)
check.tensor(sm.nn.swish(input), { 2, 2 }, expected:reshape({ 4 }):to_table(), 0)
check.tensor(sm.nn.Swish()(input), { 2, 2 }, expected:reshape({ 4 }):to_table(), 0)
local grad = sm.grad(function(value) return sm.nn.Swish()(value):sum() end)(input)
assert(grad:isfinite():all():get())
print("PASS swish function alias and Swish module")
