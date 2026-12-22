-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local layer = sm.nn.Linear(2, 2, 1730)
local other = sm.nn.Linear(2, 2, 1730)
assert(layer.weight:get(2, 2) == other.weight:get(2, 2))
sm.no_grad(function()
    layer.weight:set_(1, 1, 1):set_(2, 1, 2):set_(-1, 2, 1):set_(3, 2, 2)
    layer.bias:set_(1, 1):set_(-2, 2)
end)

local input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
check.tensor(layer(input), { 2, 2 }, { 6, 3, 12, 7 })
check.tensor(layer(sm.tensor({ 1, 2 })), { 2 }, { 6, 3 })
layer(input):sum():backward()
check.tensor(layer.weight.grad, { 2, 2 }, { 4, 6, 4, 6 })
check.tensor(layer.bias.grad, { 2 }, { 2, 2 })
check.gradient(function(x) return layer(x) end, { input })
check.fails("positive integer", function() sm.nn.Linear(0, 2) end)
