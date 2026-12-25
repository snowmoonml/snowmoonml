-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ -2.5, -1.5, -1.2, -0.5, 0, 0.5, 1.2, 1.5, 2.5 }, { 9 })
check.tensor(sm.floor(values), { 9 }, { -3, -2, -2, -1, 0, 0, 1, 1, 2 }, 0)
check.tensor(sm.ceil(values), { 9 }, { -2, -1, -1, 0, 0, 1, 2, 2, 3 }, 0)
check.tensor(sm.trunc(values), { 9 }, { -2, -1, -1, 0, 0, 0, 1, 1, 2 }, 0)
check.tensor(sm.round(values), { 9 }, { -2, -2, -1, 0, 0, 0, 1, 2, 2 }, 0)
check.tensor(values:floor(), { 9 }, { -3, -2, -2, -1, 0, 0, 1, 1, 2 }, 0)
check.tensor(values:ceil(), { 9 }, { -2, -1, -1, 0, 0, 1, 2, 2, 3 }, 0)
check.tensor(values:trunc(), { 9 }, { -2, -1, -1, 0, 0, 0, 1, 1, 2 }, 0)
check.tensor(values:round(), { 9 }, { -2, -2, -1, 0, 0, 0, 1, 2, 2 }, 0)
local bf = sm.cast(values, "bfloat16")
for _, name in ipairs({ "floor", "ceil", "trunc", "round" }) do
    local result = sm[name](bf)
    assert(result:dtype() == "bfloat16" and result:shape()[1] == 9)
    assert(values[name](values) ~= nil)
end
local large = sm.tensor({ 4503599627370496, -4503599627370496 }, { 2 })
check.tensor(sm.floor(large), { 2 }, { 4503599627370496, -4503599627370496 }, 0)
local special = sm.tensor({ 0 / 0, math.huge, -math.huge }, { 3 })
local floored = sm.floor(special)
assert(floored:get(1) ~= floored:get(1) and floored:get(2) == math.huge and floored:get(3) == -math.huge)

local dividend = sm.tensor({ 5.5, -5.5, 4, -4, 1.2 }, { 5 }, { requires_grad = true })
local divisor = sm.tensor({ 2, 2, 2, 2, -1 }, { 5 }, { requires_grad = true })
check.tensor(sm.remainder(dividend, divisor), { 5 }, { 1.5, 0.5, 0, 0, -0.8 }, 1e-6)
check.tensor(dividend:remainder(divisor), { 5 }, { 1.5, 0.5, 0, 0, -0.8 }, 1e-6)
check.tensor(sm.remainder(dividend, 2), { 5 }, { 1.5, 0.5, 0, 0, 1.2 }, 1e-6)
local bf_dividend = sm.cast(sm.tensor({ 5.5, 1.2 }, { 2 }), "bfloat16")
assert(sm.remainder(bf_dividend, 2):dtype() == "bfloat16")
local grad_a, grad_b = sm.grad(function(a, b) return sm.sum(sm.remainder(a, b)) end,
    { argnums = { 1, 2 } })(dividend, divisor)
check.tensor(grad_a, { 5 }, { 1, 1, 1, 1, 1 }, 0)
check.tensor(grad_b, { 5 }, { -2, 3, -2, 2, 2 }, 0)
check.fails("expects a floating-point tensor", function()
    sm.floor(sm.tensor({ 1, 2 }, { 2 }, { dtype = "int64" }))
end)
check.fails("share dtype and device", function() sm.remainder(dividend, sm.cast(divisor, "bfloat16")) end)
check.fails("divisor must be a number or tensor", function() sm.remainder(dividend, "2") end)
print("PASS floor/ceil/trunc/round/remainder methods, ties, BF16, special values, gradients, and validation")
