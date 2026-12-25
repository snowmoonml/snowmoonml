-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for trig tests") end

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local values = tensor({ -0.5, 0, 0.5 }, { 3 })
check.tensor(sm.atan(values), { 3 }, { math.atan(-0.5), 0, math.atan(0.5) }, 1e-6)
check.tensor(values:atan(), { 3 }, { math.atan(-0.5), 0, math.atan(0.5) }, 1e-6)
check.tensor(sm.sinh(values), { 3 }, { math.sinh(-0.5), 0, math.sinh(0.5) }, 1e-6)
check.tensor(values:sinh(), { 3 }, { math.sinh(-0.5), 0, math.sinh(0.5) }, 1e-6)
check.tensor(sm.cosh(values), { 3 }, { math.cosh(-0.5), 1, math.cosh(0.5) }, 1e-6)
check.tensor(values:cosh(), { 3 }, { math.cosh(-0.5), 1, math.cosh(0.5) }, 1e-6)
check.tensor(sm.asinh(values), { 3 }, { math.log(-0.5 + math.sqrt(0.25 + 1)), 0, math.log(0.5 + math.sqrt(0.25 + 1)) }, 1e-6)
check.tensor(values:asinh(), { 3 }, { math.log(-0.5 + math.sqrt(0.25 + 1)), 0, math.log(0.5 + math.sqrt(0.25 + 1)) }, 1e-6)
local above = tensor({ 1.2, 2 }, { 2 })
check.tensor(sm.acosh(above), { 2 }, { math.log(1.2 + math.sqrt(1.44 - 1)), math.log(2 + math.sqrt(3)) }, 1e-6)
check.tensor(above:acosh(), { 2 }, { math.log(1.2 + math.sqrt(1.44 - 1)), math.log(2 + math.sqrt(3)) }, 1e-6)
local double = tensor({ 0.25, 1.5 }, { 2 }, "float64")
assert(sm.atan(double):dtype() == "float64" and sm.acosh(double):dtype() == "float64")
local point = tensor({ 0.3, -0.2 }, { 2 }, "float32")
local gx = sm.grad(function(x) return (sm.atan(x) + sm.sinh(x) + sm.cosh(x) + sm.asinh(x)):sum() end)(point)
for index = 1, 2 do
    local value = point:get(index)
    local expected = 1 / (1 + value * value) + math.cosh(value) + math.sinh(value)
        + 1 / math.sqrt(1 + value * value)
    assert(math.abs(gx:get(index) - expected) < 1e-4)
end
local positive = tensor({ 1.3, 2 }, { 2 })
local gacosh = sm.grad(function(x) return sm.acosh(x):sum() end)(positive)
for index = 1, 2 do
    local value = positive:get(index)
    assert(math.abs(gacosh:get(index) - 1 / math.sqrt(value * value - 1)) < 1e-4)
end
local inplace = tensor({ 0.5, -0.5 }, { 2 })
assert(inplace:atan_() == inplace)
assert(math.abs(inplace:get(1) - math.atan(0.5)) < 1e-6)
check.fails("does not support integer tensors", function() sm.atan(tensor({ 1 }, { 1 }, "int64")) end)
print("PASS " .. device .. " atan/sinh/cosh/asinh/acosh forward, in-place, gradients, FP64, validation")
