-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for math tests") end

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local y = tensor({ 1, 1, 0 }, { 3 })
local x = tensor({ 1, -1, 2 }, { 3 })
check.tensor(sm.atan2(y, x), { 3 }, { math.pi / 4, 3 * math.pi / 4, 0 }, 1e-6)
check.tensor(y:atan2(x), { 3 }, { math.pi / 4, 3 * math.pi / 4, 0 }, 1e-6)
local values = tensor({ -0.5, 0, 0.5 }, { 3 })
local erf = sm.erf(values)
local erfc = sm.erfc(values)
check.tensor(erfc, { 3 }, { 1 - erf:get(1), 1, 1 - erf:get(3) }, 1e-6)
check.tensor(values:erfc(), { 3 }, { 1 - erf:get(1), 1, 1 - erf:get(3) }, 1e-6)
check.tensor(sm.cbrt(tensor({ -8, 0, 27 }, { 3 })), { 3 }, { -2, 0, 3 }, 1e-6)
check.tensor(tensor({ -8, 0, 27 }, { 3 }):cbrt(), { 3 }, { -2, 0, 3 }, 1e-6)
check.tensor(sm.exp2(tensor({ 0, 1, 3 }, { 3 })), { 3 }, { 1, 2, 8 }, 1e-6)
check.tensor(tensor({ 0, 1, 3 }, { 3 }):exp2(), { 3 }, { 1, 2, 8 }, 1e-6)
check.tensor(sm.sinc(tensor({ 0, 0.5, 1 }, { 3 })), { 3 }, { 1, 2 / math.pi, 0 }, 1e-6)
check.tensor(tensor({ 0, 0.5, 1 }, { 3 }):sinc(), { 3 }, { 1, 2 / math.pi, 0 }, 1e-6)
local double = tensor({ 0.5, 1.5 }, { 2 }, "float64")
assert(sm.exp2(double):dtype() == "float64" and sm.erfc(double):dtype() == "float64")
local point = tensor({ 0.3, 0.4 }, { 2 }, "float32")
local gx = sm.grad(function(v) return (sm.erfc(v) + sm.cbrt(v) + sm.exp2(v) + sm.sinc(v)):sum() end)(point)
for index = 1, 2 do
    local v = point:get(index)
    local angle = math.pi * v
    local sinc_derivative = math.pi * (angle * math.cos(angle) - math.sin(angle)) / (angle * angle)
    local expected = -2 / math.sqrt(math.pi) * math.exp(-(v * v))
        + 1 / (3 * (v ^ (1 / 3)) ^ 2) + math.log(2) * (2 ^ v) + sinc_derivative
    assert(math.abs(gx:get(index) - expected) < 1e-4)
end
local gy, gx_arg = sm.grad(function(a, b) return sm.atan2(a, b):sum() end,
    { argnums = { 1, 2 } })(tensor({ 1, 2 }, { 2 }), tensor({ 3, -4 }, { 2 }))
for index = 1, 2 do
    local a = index == 1 and 1 or 2
    local b = index == 1 and 3 or -4
    local denominator = a * a + b * b
    assert(math.abs(gy:get(index) - b / denominator) < 1e-5)
    assert(math.abs(gx_arg:get(index) + a / denominator) < 1e-5)
end
local inplace = tensor({ 0.25, 0.5 }, { 2 })
assert(inplace:exp2_() == inplace)
assert(math.abs(inplace:get(1) - 2 ^ 0.25) < 1e-6)
check.fails("does not support integer tensors", function() sm.exp2(tensor({ 1 }, { 1 }, "int64")) end)
print("PASS " .. device .. " atan2/erfc/cbrt/exp2/sinc forward, in-place, gradients, FP64, validation")
