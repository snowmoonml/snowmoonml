-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local image = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 })
local reflected = sm.nn.ReflectionPad2d(1)(image)
assert(reflected:shape()[2] == 5 and reflected:shape()[3] == 5)
check.tensor(reflected, { 1, 5, 5, 1 }, {
    5, 4, 5, 6, 5,
    2, 1, 2, 3, 2,
    5, 4, 5, 6, 5,
    8, 7, 8, 9, 8,
    5, 4, 5, 6, 5,
}, 0)
local replicated = sm.nn.ReplicationPad2d({ 1, 1, 1, 1 })(image)
assert(replicated:shape()[2] == 5 and replicated:shape()[3] == 5)
check.tensor(replicated, { 1, 5, 5, 1 }, {
    1, 1, 2, 3, 3,
    1, 1, 2, 3, 3,
    4, 4, 5, 6, 6,
    7, 7, 8, 9, 9,
    7, 7, 8, 9, 9,
}, 0)
local asym = sm.nn.ReflectionPad2d({ 2, 0, 1, 2 })(image)
assert(asym:shape()[2] == 6 and asym:shape()[3] == 5)
local rep_asym = sm.nn.ReplicationPad2d({ 0, 2, 2, 0 })(image)
assert(rep_asym:shape()[2] == 5 and rep_asym:shape()[3] == 5)
local bf = sm.nn.ReflectionPad2d(1)(image:cast("bfloat16"))
assert(bf:dtype() == "bfloat16" and bf:isfinite():all():get())
local grad = sm.grad(function(value)
    return sm.nn.ReflectionPad2d(1)(value):sum()
end)(image)
assert(grad:shape()[1] == 1 and grad:isfinite():all():get())
check.fails("vertical padding must be smaller", function()
    sm.nn.ReflectionPad2d(3)(image)
end)
check.fails("supports float32", function()
    sm.nn.ReplicationPad2d(1)(sm.indices({ 1, 2 }, { 1, 1, 2, 1 }))
end)
check.fails("expects {..., height, width, channels} input", function()
    sm.nn.ReflectionPad2d(1)(sm.ones({ 2, 2 }))
end)
print("PASS ReflectionPad2d and ReplicationPad2d")
