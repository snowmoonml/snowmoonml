-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
check.tensor(sm.nn.max_pool2d(image, 2), { 1, 1, 1, 1 }, { 4 }, 0)
check.tensor(sm.nn.avg_pool2d(image, 2), { 1, 1, 1, 1 }, { 2.5 }, 1e-6)
check.tensor(sm.nn.adaptive_max_pool2d(image, 1), { 1, 1, 1, 1 }, { 4 }, 0)
check.tensor(sm.nn.adaptive_avg_pool2d(image, 1), { 1, 1, 1, 1 }, { 2.5 }, 1e-6)
local sliced = sm.nn.max_pool2d(image, { 1, 2 }, { stride = { 1, 1 } })
assert(sliced:shape()[3] == 1 and sliced:shape()[2] == 2 and sliced:get(1, 1, 1, 1) == 2)
local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
check.tensor(sm.nn.max_pool3d(volume, 2), { 1, 1, 1, 1, 1 }, { 8 }, 0)
check.tensor(sm.nn.avg_pool3d(volume, 2), { 1, 1, 1, 1, 1 }, { 4.5 }, 1e-6)
check.tensor(sm.nn.adaptive_max_pool3d(volume, 1), { 1, 1, 1, 1, 1 }, { 8 }, 0)
check.tensor(sm.nn.adaptive_avg_pool3d(volume, { 1, 1, 1 }), { 1, 1, 1, 1, 1 }, { 4.5 }, 1e-6)
local grad2 = sm.grad(function(value) return sm.nn.avg_pool2d(value, 2):sum() end)(image)
assert(grad2:shape()[1] == 1 and grad2:isfinite():all():get())
local grad3 = sm.grad(function(value) return sm.nn.max_pool3d(value, 2):sum() end)(volume)
assert(grad3:shape()[1] == 1 and grad3:isfinite():all():get())
check.fails("invalid MaxPool2d option", function()
    sm.nn.max_pool2d(image, 2, { extra = 1 })
end)
check.fails("invalid MaxPool3d kernel size", function()
    sm.nn.max_pool3d(volume, 0)
end)

local expected = sm.nn.resize2d(image, { 4, 4 }, { mode = "nearest" })
check.tensor(sm.nn.interpolate(image, { 4, 4 }, { mode = "nearest" }), { 1, 4, 4, 1 }, {
    1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4,
}, 0)
check.tensor(sm.nn.upsample(image, { 4, 4 }, { mode = "nearest" }), { 1, 4, 4, 1 },
    expected:reshape({ 16 }):to_table(), 0)
local interp = sm.nn.interpolate(image, { 3, 3 })
assert(interp:shape()[2] == 3 and interp:shape()[3] == 3)
check.fails("expects [height, width, channels]", function()
    sm.nn.interpolate(sm.ones({ 2, 2 }), { 3, 3 })
end)
print("PASS functional pooling helpers, interpolate, and upsample")
