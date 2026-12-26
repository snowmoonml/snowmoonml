-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

for _, dtype in ipairs({ "float32", "float64", "bfloat16" }) do
    local parameter = sm.ones({ 3 }, { dtype = dtype }):requires_grad_()
    parameter.grad = sm.ones({ 3 }, { dtype = dtype == "bfloat16" and "float32" or dtype })
    sm.optim.zero_grad({ parameter })
    assert(parameter.grad == nil)
end
local z = sm.tensor({ 1, 2 }, { 2 }):requires_grad_()
sm.optim.zero_grad({ z })
assert(z.grad == nil)
check.fails("leaf tensors", function()
    sm.optim.zero_grad({ sm.indices({ 1, 2 }, { 2 }) })
end)
check.fails("leaf tensors", function()
    local a = sm.tensor({ 1, 2 }, { 2 }):requires_grad_()
    local b = a * 2
    sm.optim.zero_grad({ b })
end)
local a = sm.tensor({ 1, 2, 3 }, { 3 })
local b = sm.tensor({ 4 }, { 1 })
a.grad = sm.tensor({ 3, 4, 0 }, { 3 })
b.grad = sm.tensor({ 12 }, { 1 })
assert(math.abs(sm.optim.grad_norm({ a, b, a }) - 13) < 1e-6)
local _, expected_norm = sm.optim.clip_by_global_norm({ a.grad, b.grad }, 1)
assert(math.abs(sm.optim.grad_norm({ a, b }) - expected_norm) < 1e-6)
local empty = sm.tensor({ 1 }, { 1 })
assert(sm.optim.grad_norm({ empty }) == 0)
check.fails("leaf tensors", function()
    local base = sm.tensor({ 1, 2 }, { 2 }):requires_grad_()
    local tensor_value = base * 2
    sm.optim.grad_norm({ tensor_value })
end)
check.fails("separate parameter and gradient storage", function()
    local p = sm.tensor({ 1, 2 }, { 2 })
    p.grad = p
    sm.optim.grad_norm({ p })
end)
print("PASS zero_grad/grad_norm clear and validate leaf gradients")
