-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device, dtype = "float16" }
local full = { device = device }
local half_ulp = 2^-11
local samples = { -0.0, 2^-25, 2^-24, 1 + half_ulp, 1 + 3 * half_ulp, 65504, 65520, -math.huge }
local rounded = { -0.0, 0, 2^-24, 1, 1 + 2^-9, 65504, math.huge, -math.huge }
local native = sm.tensor(samples, nil, options)
local cast = sm.tensor(samples, nil, full):cast("float16")
for _, value in ipairs({ native, cast }) do
    assert(value:dtype() == "float16" and 1 / value:get(1) == -math.huge)
    check.tensor(value:cast("float32"), { #rounded }, rounded, 0)
end
local above_tie = sm.tensor({ 1 + half_ulp + 2^-40 }, nil, { device = device, dtype = "float64" })
assert(above_tie:cast("float16"):get(1) == 1 + 2^-10)
local nan = sm.tensor({ 0 / 0 }, nil, full):cast("float16"):get(1)
assert(nan ~= nan)
check.tensor(native:isfinite(), { 8 }, { true, true, true, true, true, true, false, false })

local a = sm.tensor({ 300, -300, 300, 300 }, { 2, 2 }, options):requires_grad_()
local b = sm.tensor({ 300, 300 }, { 2, 1 }, options):requires_grad_()
local product = a:matmul(b)
assert(product:dtype() == "float32")
check.tensor(product, { 2, 1 }, { 0, 180000 }, 0)
product:sum():backward()
assert(a.grad:dtype() == "float32" and b.grad:dtype() == "float32")
check.tensor(a.grad, { 2, 2 }, { 300, 300, 300, 300 }, 0)
check.tensor(b.grad, { 2, 1 }, { 600, 0 }, 0)
local strided = sm.tensor({ 300, 0, -300, 0, 300, 0, 300, 0 }, { 2, 4 }, options):slice(2, 1, 4, 2)
check.tensor(strided:matmul(b), { 2, 1 }, { 0, 180000 }, 0)

local x = sm.full({ 4, 8 }, 0.3127, full):requires_grad_()
local layer = sm.nn.Linear(8, 4, 77, device)
local function forward(value) return layer(value) end
local projection = sm.autocast("float16", forward, x)
assert(projection:dtype() == (device == "cuda" and "float16" or "float32"))
assert(sm.matmul_precision("float16", forward, x):dtype() == "float32")
local labels = sm.indices({ 1, 2, 3, 4 }, nil, full)
local loss = sm.nn.cross_entropy(projection, labels)
assert(loss:dtype() == "float32")
loss:backward()
assert(layer.weight.grad:dtype() == "float32" and x.grad:dtype() == "float32")

print("PASS " .. device .. " binary16 rounding, strided matmul, FP32 accumulation and gradients, and autocast")
