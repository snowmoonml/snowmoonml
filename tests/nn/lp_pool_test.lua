-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequence = sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 })
check.tensor(sm.nn.LPPool1d(1, 2)(sequence), { 1, 2, 1 }, { 3, 7 }, 0)
check.tensor(sm.nn.LPPool1d(2, 2)(sequence), { 1, 2, 1 },
    { math.sqrt(5), 5 }, 1e-5)
check.tensor(sm.nn.lp_pool1d(sequence, 2, 2, { stride = 1 }), { 1, 3, 1 },
    { math.sqrt(5), math.sqrt(13), math.sqrt(25) }, 1e-5)
check.tensor(sm.nn.functional.lp_pool1d(sequence, math.huge, 2), { 1, 2, 1 }, { 2, 4 }, 0)
check.tensor(sm.nn.LPPool1d(-math.huge, 2)(sequence), { 1, 2, 1 }, { 1, 3 }, 0)
local image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
check.tensor(sm.nn.LPPool2d(1, 2)(image), { 1, 1, 1, 1 }, { 10 }, 0)
check.tensor(sm.nn.LPPool2d(2, 2)(image), { 1, 1, 1, 1 }, { math.sqrt(30) }, 1e-5)
check.tensor(sm.nn.lp_pool2d(image, 2, { 1, 2 }, { stride = { 1, 1 } }), { 1, 2, 1, 1 },
    { math.sqrt(5), math.sqrt(25) }, 1e-5)
check.tensor(sm.nn.functional.lp_pool2d(image, math.huge, 2), { 1, 1, 1, 1 }, { 4 }, 0)
check.tensor(sm.nn.LPPool2d(-math.huge, 2)(image), { 1, 1, 1, 1 }, { 1 }, 0)
local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
check.tensor(sm.nn.LPPool3d(1, 2)(volume), { 1, 1, 1, 1, 1 }, { 36 }, 0)
check.tensor(sm.nn.LPPool3d(2, 2)(volume), { 1, 1, 1, 1, 1 }, { math.sqrt(204) }, 1e-5)
check.tensor(sm.nn.lp_pool3d(volume, 2, 2), { 1, 1, 1, 1, 1 }, { math.sqrt(204) }, 1e-5)
check.tensor(sm.nn.functional.lp_pool3d(volume, math.huge, 2), { 1, 1, 1, 1, 1 }, { 8 }, 0)
check.tensor(sm.nn.LPPool3d(-math.huge, 2)(volume), { 1, 1, 1, 1, 1 }, { 1 }, 0)
local l1_bf16 = sm.nn.LPPool1d(2, 2)(sequence:cast("bfloat16"))
assert(l1_bf16:dtype() == "bfloat16")
check.tensor(l1_bf16:cast("float32"), { 1, 2, 1 }, { math.sqrt(5), 5 }, 1e-2)
local grad = sm.grad(function(value) return sm.nn.LPPool1d(2, 2)(value):sum() end)(sequence)
assert(grad:shape()[1] == 1 and grad:shape()[2] == 4 and grad:isfinite():all():get())
local layer = sm.nn.LPPool2d(3, { 2, 2 })
assert(layer.norm_type == 3 and layer.kernel_size[1] == 2 and #layer:parameters() == 0)
check.fails("norm_type must be", function() sm.nn.LPPool1d(0, 2) end)
check.fails("norm_type must be", function() sm.nn.LPPool1d(0 / 0, 2) end)
check.fails("ceil_mode must be a boolean", function() sm.nn.LPPool1d(2, 2, { ceil_mode = 1 }) end)
check.tensor(sm.nn.LPPool1d(1, 2, { stride = 2, ceil_mode = true })(
    sm.tensor({ 1, 2, 3, 4, 5 }, { 1, 5, 1 })), { 1, 3, 1 }, { 3, 7, 10 }, 0)
check.tensor(sm.nn.LPPool2d(1, 2, { stride = 2, ceil_mode = true })(
    sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 })), { 1, 2, 2, 1 },
    { 12, 18, 30, 36 }, 0)
local volume_values = {}
for index = 1, 27 do volume_values[index] = index end
check.tensor(sm.nn.LPPool3d(1, 2, { stride = 2, ceil_mode = true })(
    sm.tensor(volume_values, { 1, 3, 3, 3, 1 })), { 1, 2, 2, 2, 1 },
    { 60, 72, 96, 108, 168, 180, 204, 216 }, 0)
check.fails("unknown LPPool1d option", function() sm.nn.LPPool1d(2, 2, { padding = 1 }) end)
check.fails("invalid LPPool2d kernel size", function() sm.nn.LPPool2d(2, 0) end)
check.fails("invalid LPPool3d stride", function() sm.nn.LPPool3d(2, 2, { stride = 0 }) end)
check.fails("batched channels-last tensor", function() sm.nn.lp_pool1d(sm.ones({ 2 }), 2, 2) end)
check.fails("supports float32, float64, and bfloat16", function()
    sm.nn.lp_pool1d(sm.indices({ 1, 2, 3, 4 }, { 1, 4, 1 }), 2, 2)
end)
print("PASS LPPool1d/2d/3d, p=1/2/3/inf/-inf, stride, functional aliases, BF16, gradients, and validation")
