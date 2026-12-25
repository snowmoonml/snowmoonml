-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for trig tests") end

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local angles = tensor({ 0, math.pi / 6, math.pi / 4, math.pi / 3 }, { 4 })
check.tensor(sm.sin(angles), { 4 }, { 0, 0.5, math.sqrt(2) / 2, math.sqrt(3) / 2 }, 1e-6)
check.tensor(angles:sin(), { 4 }, { 0, 0.5, math.sqrt(2) / 2, math.sqrt(3) / 2 }, 1e-6)
check.tensor(sm.cos(angles), { 4 }, { 1, math.sqrt(3) / 2, math.sqrt(2) / 2, 0.5 }, 1e-6)
check.tensor(angles:cos(), { 4 }, { 1, math.sqrt(3) / 2, math.sqrt(2) / 2, 0.5 }, 1e-6)
check.tensor(sm.tan(angles), { 4 }, { 0, 1 / math.sqrt(3), 1, math.sqrt(3) }, 1e-6)
check.tensor(angles:tan(), { 4 }, { 0, 1 / math.sqrt(3), 1, math.sqrt(3) }, 1e-6)
local values = tensor({ -0.8, 0, 0.5 }, { 3 })
local arcsin = sm.asin(values)
local arccos = sm.acos(values)
check.tensor(arcsin, { 3 }, { math.asin(-0.8), 0, math.pi / 6 }, 1e-6)
check.tensor(values:asin(), { 3 }, { math.asin(-0.8), 0, math.pi / 6 }, 1e-6)
check.tensor(arccos, { 3 }, { math.acos(-0.8), math.pi / 2, math.pi / 3 }, 1e-6)
check.tensor(values:acos(), { 3 }, { math.acos(-0.8), math.pi / 2, math.pi / 3 }, 1e-6)
local double = tensor({ 0.25, -0.5 }, { 2 }, "float64")
assert(sm.sin(double):dtype() == "float64" and sm.asin(double):dtype() == "float64")
local point = tensor({ 0.3, -0.2 }, { 2 }, "float32")
local gx = sm.grad(function(x) return (sm.sin(x) + sm.cos(x) + sm.tan(x) + sm.asin(x) + sm.acos(x)):sum() end)(point)
local x = point:to_table()
for index = 1, 2 do
    local value = x[index]
    local expected = math.cos(value) - math.sin(value) + 1 / (math.cos(value) ^ 2)
    assert(math.abs(gx:get(index) - expected) < 1e-4)
end
if device == "cuda" then
    local moving = tensor({ 0.2, -0.3 }, { 2 }):requires_grad_()
    local loss = sm.tan(moving):sum()
    loss:backward()
    assert(moving.grad:device() == "cuda" and moving.grad:isfinite():all():get())
end
check.fails("does not support integer tensors", function()
    sm.sin(tensor({ 0 }, { 1 }, "int64"))
end)
print("PASS " .. device .. " sin/cos/tan/asin/acos forward, gradients, FP64, validation")
