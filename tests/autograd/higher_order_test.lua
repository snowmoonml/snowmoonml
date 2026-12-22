-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local grad = sm.grad

local function tensor(values, shape) return sm.tensor(values, shape, { device = device }) end
local function scalar(value) return tensor({ value }, {}) end
local function close(actual, expected)
    assert(math.abs(actual - expected) <= 2e-6, ("expected %.8g, got %.8g"):format(expected, actual))
end

local function cubic(x) return x * x * x end
local first = grad(cubic)
local second = grad(first)
local third = grad(second)
local x = scalar(2):requires_grad_()
assert(first(x):get() == 12 and second(x):get() == 12 and third(x):get() == 6 and grad(third)(x):get() == 0)
assert(x.grad == nil and not second(x):requires_grad())
assert(grad(grad(function(a) return a * 4 end))(x):get() == 0)

local mixed = grad(function(a, b)
    local _, derivatives = sm.value_and_grad(function(inner) return b * (inner * inner + inner) end)(a)
    return derivatives[1]
end)
local da, db = mixed(x, scalar(3))
assert(da:get() == 6 and db:get() == 5)
local value_path = grad(function(a) return (sm.value_and_grad(cubic)(a)) end)
assert(value_path(x):get() == first(x):get())
local function product(a, b) return a * b end
assert(grad(function(a) return (grad(product)(a, a)) end)(x):get() == 1)
assert(grad(function(a) return sm.no_grad(first, a) * a end)(x):get() == 12)

local function sigmoid(a) return a:sigmoid() end
close(grad(grad(grad(sigmoid)))(scalar(0)):get(), -0.125)
close(grad(grad(sm.nn.silu))(scalar(0)):get(), 0.5)
close(grad(grad(function(a) return sm.nn.gelu(a, "none") end))(scalar(0)):get(), math.sqrt(2 / math.pi))
local compiled = grad(grad(sm.jit(function(a) return cubic(a) + a end)))
assert(compiled(x):get() == 12)
local outer_only = sm.jit(function(a) return a * a + a end)
local function differentiated_constant(a)
    return (grad(function(b) return b * outer_only(a) end)(scalar(3)))
end
assert(grad(differentiated_constant)(x):get() == 5)

local function hvp(fn, point, direction)
    local derivative = grad(fn)
    return grad(function(a) return (derivative(a) * direction):sum() end)(point)
end

local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local direction = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local strided = hvp(function(a)
    local view = a:slice(2, 1, 3, 2):select(1, 2)
    return (view * view):sum()
end, matrix, direction)
check.tensor(strided, { 2, 3 }, { 0, 0, 0, 8, 0, 12 })

local ids = sm.indices({ 2, 2, 4 }, nil, { device = device })
local gathered = hvp(function(a)
    local values = sm.gather(a, 1, ids)
    return (values * values):sum()
end, tensor({ 0.2, 0.3, 0.4, 0.5 }), tensor({ 1, 2, 3, 4 }))
check.tensor(gathered, { 4 }, { 0, 8, 0, 8 })

local labels = sm.indices({ 2 }, nil, { device = device })
local logits, v = { 1, 2, 3 }, { 0.2, -0.4, 0.7 }
local curvature = hvp(function(a) return sm.nn.cross_entropy(a, labels) end,
    tensor(logits, { 1, 3 }), tensor(v, { 1, 3 }))
local mass, weighted = 0, 0
for i = 1, #logits do
    mass = mass + math.exp(logits[i])
    weighted = weighted + math.exp(logits[i]) * v[i]
end
for i = 1, #logits do close(curvature:get(1, i), math.exp(logits[i]) / mass * (v[i] - weighted / mass)) end

local opaque = sm.custom_gradient(function(a) return a * a, { input = a } end,
    function(saved, g) return 2 * g * saved.input end)
assert(grad(opaque)(x):get() == 4)
check.fails("higher-order differentiation is unavailable for custom_gradient", function() grad(grad(opaque))(x) end)
local function mutate(a)
    local saved = a * a
    sm.no_grad(function() a:add_(1) end)
    return saved
end
check.fails("saved input 1 was modified in place", function() grad(grad(mutate))(scalar(2)) end)
assert(second(x):get() == 12 and x.grad == nil)

print("PASS " .. device .. " nested reverse mode, mixed partials, Hessian-vector products, and unsupported rule errors")
