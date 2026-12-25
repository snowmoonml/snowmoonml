-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local predictions = sm.tensor({ 0, 0 }, { 1, 2 })
local targets = sm.tensor({ 1, 0 }, { 1, 2 })
local multilabel = sm.nn.multilabel_soft_margin_loss(predictions, targets)
assert(math.abs(multilabel:get() - math.log(2)) < 1e-5)
local multilabel_none = sm.nn.multilabel_soft_margin_loss(predictions, targets, { reduction = "none" })
check.tensor(multilabel_none, { 1 }, { math.log(2) }, 1e-5)
local multilabel_module = sm.nn.MultiLabelSoftMarginLoss({ reduction = "sum" })
assert(math.abs(multilabel_module(predictions, targets):get() - math.log(2)) < 1e-5)
local multilabel_grad = sm.grad(function(value)
    return sm.nn.multilabel_soft_margin_loss(value, targets)
end)(predictions)
assert(multilabel_grad:isfinite():all():get())
local bf = sm.nn.multilabel_soft_margin_loss(predictions:cast("bfloat16"), targets:cast("bfloat16"))
assert(bf:isfinite():all():get())
local axis_input = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 })
local axis_target = sm.tensor({ 1, 0, 1, 0 }, { 2, 2 })
assert(math.abs(sm.nn.multilabel_soft_margin_loss(axis_input, axis_target, { axis = 1 }):get()
    - math.log(2)) < 1e-5)
check.fails("unknown multilabel soft margin loss option", function()
    sm.nn.multilabel_soft_margin_loss(predictions, targets, { extra = 1 })
end)
check.fails("axis must be a valid", function()
    sm.nn.multilabel_soft_margin_loss(predictions, targets, { axis = 3 })
end)

local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
local padded3 = sm.nn.ZeroPad3d(1)(volume)
assert(padded3:shape()[1] == 1 and padded3:shape()[2] == 4 and padded3:shape()[3] == 4
    and padded3:shape()[4] == 4 and padded3:shape()[5] == 1)
assert(padded3:sum():get() == 36)
assert(padded3:get(1, 2, 2, 2, 1) == 1 and padded3:get(1, 3, 3, 3, 1) == 8)
local constant3 = sm.nn.ConstantPad3d({ 1, 0, 0, 0, 0, 0 }, -1)(sm.tensor(
    { 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }))
assert(constant3:shape()[4] == 3)
assert(constant3:get(1, 1, 1, 1, 1) == -1 and constant3:get(1, 1, 1, 2, 1) == 1
    and constant3:get(1, 1, 1, 3, 1) == 2)
local unbatched3 = sm.nn.ZeroPad3d({ 0, 0, 0, 0, 1, 1 })(sm.tensor(
    { 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2, 1 }))
assert(unbatched3:shape()[1] == 4 and unbatched3:shape()[2] == 2)
local bf3 = sm.nn.ZeroPad3d(1)(volume:cast("bfloat16"))
assert(bf3:dtype() == "bfloat16" and bf3:isfinite():all():get())
local pad3_grad = sm.grad(function(value) return sm.nn.ZeroPad3d(1)(value):sum() end)(volume)
assert(pad3_grad:shape()[2] == 2 and pad3_grad:isfinite():all():get())
check.fails("negative exact integers", function() sm.nn.ZeroPad3d(-1) end)
check.fails("six entries", function() sm.nn.ZeroPad3d({ 1, 2, 3 }) end)
check.fails("expects {..., depth, height, width, channels} input", function()
    sm.nn.ZeroPad3d(1)(sm.ones({ 2, 2, 1 }))
end)

local image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
local upsample = sm.nn.Upsample({ 4, 4 }, { mode = "nearest" })
check.tensor(upsample(image), { 1, 4, 4, 1 }, {
    1, 1, 2, 2,
    1, 1, 2, 2,
    3, 3, 4, 4,
    3, 3, 4, 4,
}, 0)
local bilinear = sm.nn.Upsample({ 3, 3 })
assert(bilinear(image):shape()[2] == 3 and bilinear(image):shape()[3] == 3)
local upsample_grad = sm.grad(function(value)
    return sm.nn.Upsample({ 3, 3 })(value):sum()
end)(image)
assert(upsample_grad:isfinite():all():get())
assert(sm.nn.Upsample({ 4, 4 }, { mode = "nearest" })(image:cast("bfloat16")):dtype() == "bfloat16")
check.fails("size must be a {height, width} pair", function() sm.nn.Upsample(4) end)
check.fails("unknown Upsample option", function() sm.nn.Upsample({ 4, 4 }, { extra = 1 }) end)
check.fails("mode must be", function() sm.nn.Upsample({ 4, 4 }, { mode = "bicubic" }) end)
print("PASS MultiLabelSoftMarginLoss, 3D padding, and Upsample")
