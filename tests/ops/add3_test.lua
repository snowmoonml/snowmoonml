-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local registry = require("snowmoon.ops.registry")

local device = arg[1] or "cpu"
local options = { device = device }
local function tensor(values, shape, tracked)
    return sm.tensor(values, shape, { device = device, requires_grad = tracked })
end

local a = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, true)
local b = tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 }, true)
local bias = tensor({ 0.5, 1, 1.5 }, { 3 }, true)
local output = registry.call("add3", a, b, bias)
check.tensor(output, { 2, 3 }, { 11.5, 23, 34.5, 44.5, 56, 67.5 }, 1e-6)
output:sum():backward()
check.tensor(a.grad, { 2, 3 }, { 1, 1, 1, 1, 1, 1 })
check.tensor(b.grad, { 2, 3 }, { 1, 1, 1, 1, 1, 1 })
check.tensor(bias.grad, { 3 }, { 2, 2, 2 })
a:zero_grad(); b:zero_grad(); bias:zero_grad()
local broadcast_b = tensor({ 10, 20, 30 }, { 1, 3 })
check.tensor(registry.call("add3", a, broadcast_b, bias), { 2, 3 }, { 11.5, 23, 34.5, 14.5, 26, 37.5 }, 1e-6)
local scalar_bias = tensor({ 2 }, {})
check.tensor(registry.call("add3", a, broadcast_b, scalar_bias), { 2, 3 }, { 13, 24, 35, 16, 27, 38 }, 1e-6)
local compiled = sm.jit(function(x, y, z) return registry.call("add3", x, y, z) end)
check.tensor(compiled(a, b, bias), { 2, 3 }, { 11.5, 23, 34.5, 44.5, 56, 67.5 }, 1e-6)
assert(pcall(registry.call, "add3", a, b, "bad") == false)
print("PASS " .. device .. " internal add3 broadcast, gradients, and JIT")
