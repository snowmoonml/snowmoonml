-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
local zero_pad = sm.nn.ZeroPad2d({ 1, 1, 1, 1 })
local padded = zero_pad(x)
assert(padded:shape()[1] == 1 and padded:shape()[2] == 4 and padded:shape()[3] == 4 and padded:shape()[4] == 1)
check.tensor(padded, { 1, 4, 4, 1 }, {
    0, 0, 0, 0,
    0, 1, 2, 0,
    0, 3, 4, 0,
    0, 0, 0, 0,
}, 0)
local constant_pad = sm.nn.ConstantPad2d(1, -1)
check.tensor(constant_pad(x), { 1, 4, 4, 1 }, {
    -1, -1, -1, -1,
    -1, 1, 2, -1,
    -1, 3, 4, -1,
    -1, -1, -1, -1,
}, 0)
local scalar_pad = sm.nn.ZeroPad2d(2)
assert(scalar_pad(x):shape()[2] == 6 and scalar_pad(x):shape()[3] == 6)
local unbatched = sm.nn.ZeroPad2d({ 1, 0, 0, 1 })(sm.tensor({ 1, 2, 3, 4 }, { 2, 2, 1 }))
assert(unbatched:shape()[1] == 3 and unbatched:shape()[2] == 3)
local bf = zero_pad(x:cast("bfloat16"))
assert(bf:dtype() == "bfloat16" and bf:isfinite():all():get())
local g = sm.grad(function(value) return constant_pad(value):sum() end)(x)
assert(g:shape()[1] == 1 and g:isfinite():all():get())
check.fails("non-negative exact integers", function() sm.nn.ZeroPad2d(-1) end)
check.fails("four entries", function() sm.nn.ZeroPad2d({ 1, 2 }) end)
check.fails("finite number", function() sm.nn.ConstantPad2d(1, 0 / 0) end)

local channels = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 1, 8 })
local shuffled = sm.nn.channel_shuffle(channels, 2)
-- split [1..4],[5..8], interleave groups -> [1,5,2,6,3,7,4,8]
check.tensor(shuffled, { 1, 1, 1, 8 }, { 1, 5, 2, 6, 3, 7, 4, 8 }, 0)
local shuffled4 = sm.nn.channel_shuffle(channels, 4)
check.tensor(shuffled4, { 1, 1, 1, 8 }, { 1, 3, 5, 7, 2, 4, 6, 8 }, 0)
assert(sm.nn.ChannelShuffle(2)(channels):shape()[4] == 8)
local bfs = sm.nn.channel_shuffle(channels:cast("bfloat16"), 2)
assert(bfs:dtype() == "bfloat16" and bfs:isfinite():all():get())
local cg = sm.grad(function(value) return sm.nn.channel_shuffle(value, 2):sum() end)(channels)
assert(cg:shape()[4] == 8 and cg:isfinite():all():get())
check.fails("groups must be a positive", function() sm.nn.channel_shuffle(channels, 0) end)
check.fails("divisible by groups", function() sm.nn.channel_shuffle(channels, 3) end)
print("PASS ZeroPad2d, ConstantPad2d, and ChannelShuffle")
