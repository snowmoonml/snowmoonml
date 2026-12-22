-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local relu = sm.nn.ReLU()
assert(#relu:parameters() == 0)
local input = sm.tensor({ -2, 0, 3 }):requires_grad_()
local output = relu(input)
check.tensor(output, { 3 }, { 0, 0, 3 })
output:sum():backward()
check.tensor(input.grad, { 3 }, { 0, 0, 1 })
check.gradient(function(x) return relu(x) end, { sm.tensor({ -2, 0.5, 3 }) })
