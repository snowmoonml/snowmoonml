-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local line = sm.tensor({ 1, 2, 3 }, { 1, 3, 1 }, { requires_grad = true })
local pad1 = sm.nn.CircularPad1d(1)
check.tensor(pad1(line), { 1, 5, 1 }, { 3, 1, 2, 3, 1 }, 0)
check.tensor(sm.nn.circular_pad1d(line, { 1, 2 }), { 1, 6, 1 }, { 3, 1, 2, 3, 1, 2 }, 0)
local grad = sm.grad(function(x) return sm.sum(sm.nn.CircularPad1d(1)(x)) end)(line)
check.tensor(grad, { 1, 3, 1 }, { 2, 1, 2 }, 0)

local image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
check.tensor(sm.nn.CircularPad2d(1)(image), { 1, 4, 4, 1 },
    { 4, 3, 4, 3, 2, 1, 2, 1, 4, 3, 4, 3, 2, 1, 2, 1 }, 0)
check.tensor(sm.nn.circular_pad2d(image, 1), { 1, 4, 4, 1 },
    { 4, 3, 4, 3, 2, 1, 2, 1, 4, 3, 4, 3, 2, 1, 2, 1 }, 0)
local bf_image = sm.cast(image, "bfloat16")
assert(sm.nn.CircularPad2d(1)(bf_image):dtype() == "bfloat16")

local volume = sm.tensor({ 1, 2 }, { 1, 2, 1, 1, 1 })
check.tensor(sm.nn.CircularPad3d({ 0, 0, 0, 0, 1, 1 })(volume), { 1, 4, 1, 1, 1 }, { 2, 1, 2, 1 }, 0)
check.tensor(sm.nn.circular_pad3d(volume, { 0, 0, 0, 0, 1, 1 }), { 1, 4, 1, 1, 1 }, { 2, 1, 2, 1 }, 0)
check.fails("padding entries must be non-negative exact integers", function()
    sm.nn.CircularPad2d(-1)
end)
check.fails("requires a non-empty input extent", function()
    sm.nn.CircularPad1d(1)(sm.tensor({}, { 1, 0, 1 }))
end)
check.fails("expects a tensor", function() sm.nn.CircularPad2d(1)(nil) end)
print("PASS CircularPad1d/2d/3d modules/functions, BF16, gradients, validation")
