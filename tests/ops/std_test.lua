-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 3, 2, 6, 3, 9, 4, 12 }, { 2, 2, 2 }):requires_grad_()
check.tensor(sm.std(x, 3), { 2, 2 }, { 1, 2, 3, 4 })
check.tensor(x:std(3, true, 1), { 2, 2, 1 }, { math.sqrt(2), math.sqrt(8), math.sqrt(18), math.sqrt(32) }, 3e-7)
local seed = sm.tensor({ 2, 6, 4, 8 }, { 2, 2 }):transpose(1, 2)
x:std(3):backward(seed)
check.tensor(x.grad, { 2, 2, 2 }, { -1, 1, -2, 2, -3, 3, -4, 4 })

local singleton = sm.tensor({ 9 }):requires_grad_()
local singleton_std = singleton:std()
check.tensor(singleton_std, {}, { 0 })
singleton_std:backward()
check.tensor(singleton.grad, { 1 }, { 0 })
local sample = sm.tensor({ 9 }):requires_grad_()
local undefined = sample:std(nil, false, 1)
assert(undefined:get() ~= undefined:get())
undefined:backward()
assert(sample.grad:get(1) ~= sample.grad:get(1))

local large = sm.tensor({ -3e38, 3e38 }):requires_grad_()
local large_std = large:std()
assert(large_std:get() == large:get(2), "std should stay finite when variance overflows float32")
large_std:backward()
check.tensor(large.grad, { 2 }, { -0.5, 0.5 })
local tiny = sm.tensor({ -1e-32, 1e-32 })
assert(tiny:std():get() == tiny:get(2), "std should survive variance underflow")

local low = sm.tensor({ 1, 3 }):cast("bfloat16"):requires_grad_()
local corrected = low:std(nil, false, 1)
assert(corrected:dtype() == "bfloat16")
corrected:backward()
check.tensor(low.grad, { 2 }, { -math.sqrt(0.5), math.sqrt(0.5) }, 1e-7)
local transposed = sm.tensor({ 1, 3, 2, 6, 3, 9 }, { 3, 2 }):transpose(1, 2)
check.gradient(function(input) return input:std(1, false, 1) end, { transposed })

local layer = sm.nn.LayerNorm(3, 1e-3, x:device(), false)
local input = sm.tensor({ 1, 4, 7, -5, -1, 3 }, { 2, 3 })
local normalized = (input - input:mean(2, true)) / (input:var(2, true) + 1e-3):sqrt()
assert((normalized - layer(input)):abs():max():get() < 2e-6)
