-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local a, b = tensor({ 1, 2, 3 }), tensor({ 4, 5, 6 })
check.tensor(sm.stack({ a, b }), { 2, 3 }, { 1, 2, 3, 4, 5, 6 })
check.tensor(sm.stack({ a, b }, 2), { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
check.tensor(sm.stack({ tensor({ 2 }, {}), tensor({ 7 }, {}) }), { 2 }, { 2, 7 })
check.tensor(sm.stack({ tensor({}, { 2, 0 }), tensor({}, { 2, 0 }) }, 3), { 2, 0, 2 }, {})
local independent = sm.stack({ a })
independent:set_(100, 1, 1)
assert(a:get(1) == 1)

local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local left = matrix:transpose(1, 2)
local right = tensor({ 9 }, { 1 }):expand({ 3, 2 })
local result, allocations = check.allocations(function() return sm.stack({ left, right }, 2) end)
assert(allocations == 1, "stack should allocate only its result")
check.tensor(result, { 3, 2, 2 }, { 1, 4, 9, 9, 2, 5, 9, 9, 3, 6, 9, 9 })
local grad_left, grad_right = sm.grad(function(x, y)
    local values = sm.stack({ x, y, x }, 2)
    return (values * values):sum()
end)(left, right)
check.tensor(grad_left, { 3, 2 }, { 4, 16, 8, 20, 12, 24 })
check.tensor(grad_right, { 3, 2 }, { 18, 18, 18, 18, 18, 18 })

local narrow = tensor({ 4 }, nil, "int32")
local wide = tensor({ 16777217LL }, nil, "int64")
local low = tensor({ 1.25 }, nil, "bfloat16")
local fp = tensor({ 2.5 }):requires_grad_()
local ints = sm.stack({ narrow, wide }, { casting = "safe" })
assert(ints:dtype() == "int64" and ints:get(2, 1) == 16777217LL)
local both = sm.stack({ low, fp }, { casting = "safe" })
assert(both:dtype() == "float32")
check.tensor(both, { 2, 1 }, { 1.25, 2.5 })
local mixed = sm.stack({ wide, fp, low })
assert(mixed:dtype() == "float32")
check.tensor(mixed, { 3, 1 }, { 16777216, 2.5, 1.25 })
mixed:sum():backward()
check.tensor(fp.grad, { 1 }, { 1 })
local explicit = sm.stack({ low, fp }, 2, { dtype = "bfloat16", casting = "unsafe" })
assert(explicit:dtype() == "bfloat16")
check.tensor(explicit, { 1, 2 }, { 1.25, 2.5 })
local reordered = sm.stack({ low, wide, fp })
assert(reordered:dtype() == "float32")
check.tensor(reordered, { 3, 1 }, { 1.25, 16777216, 2.5 })

local compiled = sm.jit(function(x, y) return sm.stack({ x, y }, 3) end)
check.tensor(compiled(left, right), { 3, 2, 2 }, { 1, 9, 4, 9, 2, 9, 5, 9, 3, 9, 6, 9 })
check.gradient(compiled, { left, right })
local high_shape = { 1, 1, 1, 1, 1, 1, 1, 1, 2 }
local high = sm.stack({ tensor({ 1, 2 }, high_shape, "bfloat16"), tensor({ 3, 4 }, high_shape) }, 10)
check.tensor(high, { 1, 1, 1, 1, 1, 1, 1, 1, 2, 2 }, { 1, 3, 2, 4 })

check.fails("stack expects at least one tensor", function() sm.stack({}) end)
check.fails("stack expects a list of tensors", function() sm.stack({ a, 1 }) end)
check.fails("stack axis", function() sm.stack({ a }, 3) end)
check.fails("same shape", function() sm.stack({ a, matrix }) end)
check.fails("same shape", function() sm.stack({ a, tensor({ 1, 2 }) }) end)
check.fails("cannot safely cast int64 to float32", function() sm.stack({ wide, fp }, 1, { casting = "safe" }) end)
check.fails("cannot safely cast float32 to bfloat16", function() sm.stack({ fp, low }, 1, { dtype = "bfloat16" }) end)
check.fails("unknown stack option", function() sm.stack({ a }, 1, { typo = true }) end)
if device == "cuda" then
    check.fails("tensor devices must match", function() sm.stack({ a, a:to("cpu") }) end)
end

print("PASS " .. device .. " stack shapes, strided inputs, gradients, and shared promotion")
