-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixtures = require("tests.fixtures.einsum")

local device = arg[1] or "cpu"
local function tensor(values, shape, options)
    options = options or {}
    return sm.tensor(values, shape, { device = device, dtype = options.dtype or "float32" })
end

for _, case in ipairs(fixtures) do
    local inputs = {}
    for index, input in ipairs(case.inputs) do
        inputs[index] = tensor(input.values, input.shape, { dtype = case.dtype })
    end
    local actual = sm.einsum(case.equation, unpack(inputs))
    local tolerance = case.dtype == "float64" and 1e-12 or 3e-5
    check.tensor(actual, case.expected.shape, case.expected.values, tolerance)
    assert(actual:dtype() == case.dtype, case.name .. " returned the wrong dtype")
    assert(actual:device() == device, case.name .. " returned the wrong device")
end
print("PASS " .. device .. " einsum matches " .. #fixtures .. " NumPy reference cases")

local function random(shape, seed, dtype)
    local value = sm.randn(shape, sm.random.generator(seed), { device = device })
    if dtype == "float64" then value = value:cast("float64") end
    return value
end

check.gradient(function(a, b)
    return sm.einsum("bij,bjk->bik", a, b)
end, { random({ 2, 2, 3 }, 1), random({ 2, 3, 2 }, 2) })
check.gradient(function(a)
    return sm.einsum("ii->i", a)
end, { random({ 2, 2 }, 3) })
check.gradient(function(a, b)
    return sm.einsum("...ij,...jk->...ki", a, b)
end, { random({ 2, 1, 2, 2 }, 4), random({ 2, 2, 2 }, 5) })
check.gradient(function(a)
    return sm.einsum("ijik->ijk", a)
end, { random({ 2, 2, 2, 2 }, 6) })

local a = random({ 2, 3, 4 }, 11):requires_grad_()
local b = random({ 2, 4, 5 }, 12):requires_grad_()
local expected = a:matmul(b)
local actual = sm.einsum("bij,bjk->bik", a, b)
assert((actual - expected):abs():max():get() < 1e-6)
local weights = random({ 2, 3, 5 }, 13)
local function loss(x, y)
    return (sm.einsum("bij,bjk->bik", x, y) * weights):sum()
end
local grads = { sm.grad(loss)(a, b) }
local actual_loss = loss(a, b)
actual_loss:backward()
assert((a.grad - grads[1]):abs():max():get() < 1e-5)
assert((b.grad - grads[2]):abs():max():get() < 1e-5)

local float64 = sm.einsum("ij,jk->ik",
    random({ 2, 2 }, 21, "float64"), random({ 2, 2 }, 22, "float64"))
assert(float64:dtype() == "float64")
assert((float64 - sm.einsum("ij,jk->ik",
    random({ 2, 2 }, 21):cast("float64"), random({ 2, 2 }, 22):cast("float64"))):abs():max():get() < 1e-12)

local compiled_matmul = sm.jit(function(x, y)
    return sm.einsum("...ij,...jk->...ik", x, y)
end)
local jit_a, jit_b = random({ 2, 2, 2, 3 }, 31), random({ 3, 4 }, 32)
assert((compiled_matmul(jit_a, jit_b) - sm.einsum("...ij,...jk->...ik", jit_a, jit_b)):abs():max():get() < 1e-6)
local compiled_diagonal = sm.jit(function(x) return sm.einsum("ii->i", x) end)
local diag_input = random({ 3, 3 }, 33)
assert((compiled_diagonal(diag_input) - sm.einsum("ii->i", diag_input)):abs():max():get() < 1e-6)
local compiled_chain = sm.jit(function(x, y, z)
    return sm.einsum("abc,cd,de->abe", x, y, z)
end)
local c1, c2, c3 = random({ 2, 2, 2 }, 34), random({ 2, 2 }, 35), random({ 2, 2 }, 36)
assert((compiled_chain(c1, c2, c3) - sm.einsum("abc,cd,de->abe", c1, c2, c3)):abs():max():get() < 1e-6)

check.fails("float32 and float64", function() sm.einsum("i->i", sm.indices({ 1, 2 })) end)
check.fails("share a device and dtype", function()
    sm.einsum("i,i->i", sm.tensor({ 1, 2 }), sm.tensor({ 1, 2 }, nil, { dtype = "float64" }))
end)
check.fails("expects 2 operands but received 1", function()
    sm.einsum("i,i->i", sm.tensor({ 1, 2 }))
end)
check.fails("has 2 subscripts for a 3-dimensional tensor", function()
    sm.einsum("ij->i", sm.tensor({ 1, 2, 3 }, { 1, 1, 3 }))
end)
check.fails("appears more than once", function()
    sm.einsum("ij->ii", sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }))
end)
check.fails("is not in any input", function()
    sm.einsum("ij->k", sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }))
end)
check.fails("requires matching dimensions", function()
    sm.einsum("ii->i", sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }))
end)
check.fails("contains more than one '->'", function()
    sm.einsum("ij->j->i", sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }))
end)
check.fails("contains more than one ellipsis", function()
    sm.einsum("i...j...k->...", sm.tensor({ 1, 2 }, { 1, 2 }))
end)
check.fails("has invalid ellipsis", function()
    sm.einsum("i..j->ij", sm.tensor({ 1, 2 }, { 1, 2 }))
end)
check.fails("not present in any input operand", function()
    sm.einsum("ij->...ij", sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }))
end)
check.fails("incompatible dimensions", function()
    sm.einsum("ij,jk->ik", sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }),
        sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 4, 2 }))
end)
check.fails("has invalid subscript", function()
    sm.einsum("ij->i!", sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }))
end)
check.fails("at least one operand", function() sm.einsum("->") end)
print("PASS " .. device .. " einsum gradients, matmul parity, dtype checks, JIT replay, and validation")
