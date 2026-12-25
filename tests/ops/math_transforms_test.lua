-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local point = sm.tensor({ 0.2, -0.3 }, { 2 })
local tangent = sm.tensor({ 1, -1 }, { 2 })
local function f(x)
    return sm.sin(x) + sm.cos(x) + sm.atan(x) + sm.sinh(x) + sm.atanh(x) + sm.sinc(x) + sm.exp2(x)
end
local value, jvp_value = sm.jvp(f, { point }, { tangent })
check.tensor(value, { 2 }, { f(point):get(1), f(point):get(2) }, 1e-6)
local gx = sm.grad(function(x) return f(x):sum() end)(point)
local expected = sm.grad(function(x) return sm.sin(x):sum() end)(point)
assert(math.abs(jvp_value:get(1) - gx:get(1)) < 1e-5)
assert(math.abs(expected:get(1) - math.cos(0.2)) < 1e-6)

local compiled_function = function(x) return sm.sin(x) + sm.atan(x) + sm.sinc(x) + sm.exp2(x) end
local compiled = sm.jit(compiled_function)
local compiled_value = compiled(point)
local eager_value = compiled_function(point)
check.tensor(compiled_value, { 2 }, { eager_value:get(1), eager_value:get(2) }, 1e-6)

local nested = sm.grad(function(x)
    return sm.grad(function(y) return sm.sin(y):sum() end)(x):sum()
end)(point)
check.tensor(nested, { 2 }, { -math.sin(0.2), -math.sin(-0.3) }, 1e-5)

local batched = sm.tensor({ 0.2, -0.3, 0.4, -0.5 }, { 2, 2 })
local mapped = sm.vmap(function(row) return sm.sinc(row) end)(batched)
for row = 1, 2 do
    for column = 1, 2 do
        local value = batched:get(row, column)
        local expected_value = value == 0 and 1 or math.sin(math.pi * value) / (math.pi * value)
        assert(math.abs(mapped:get(row, column) - expected_value) < 1e-6)
    end
end

local a = sm.tensor({ 1, 5 }, { 2 }, { requires_grad = true })
local b = sm.tensor({ 2, 4 }, { 2 }, { requires_grad = true })
local gradient = sm.grad(function(x, y) return (sm.fmax(x, y) + sm.fmin(x, y)):sum() end,
    { argnums = { 1, 2 } })(a, b)
check.tensor(gradient, { 2 }, { 1, 1 }, 0)
local fmax_jvp = sm.jvp(function(x) return sm.fmax(x, b) end,
    { sm.tensor({ 1, 5 }, { 2 }) }, { sm.tensor({ 1, 1 }, { 2 }) })
check.tensor(fmax_jvp, { 2 }, { 2, 5 }, 0)

local input = sm.tensor({ 0.2 }, { 1 }, { requires_grad = true })
local saved = sm.sin(input):sum()
sm.no_grad(function() input:fill_(0.5) end)
check.fails("modified in place", function() saved:backward() end)
print("PASS trig/math JVP, higher-order, JIT, vmap, fmax/fmin transforms, saved-version checks")
