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
-- Functional flat padding arrays and modes (channels-last conventions).
local flat = sm.nn.functional.pad(x, { 1, 1, 1, 1 }, { value = 2 })
check.tensor(flat, { 1, 4, 4, 1 }, {
    2, 2, 2, 2,
    2, 1, 2, 2,
    2, 3, 4, 2,
    2, 2, 2, 2,
}, 0)
check.tensor(sm.nn.pad(x, { 1, 1 }, { value = 0 }), { 1, 2, 4, 1 },
    { 0, 1, 2, 0, 0, 3, 4, 0 }, 0)
local reflected = sm.nn.functional.pad(x, { 1, 1, 1, 1 }, { mode = "reflect" })
check.tensor(reflected, { 1, 4, 4, 1 }, {
    4, 3, 4, 3,
    2, 1, 2, 1,
    4, 3, 4, 3,
    2, 1, 2, 1,
}, 0)
local replicated = sm.nn.functional.pad(x, { 1, 1, 1, 1 }, { mode = "replicate" })
check.tensor(replicated, { 1, 4, 4, 1 }, {
    1, 1, 2, 2,
    1, 1, 2, 2,
    3, 3, 4, 4,
    3, 3, 4, 4,
}, 0)
local circular = sm.nn.functional.pad(x, { 1, 1, 1, 1 }, { mode = "circular" })
check.tensor(circular, { 1, 4, 4, 1 }, {
    4, 3, 4, 3,
    2, 1, 2, 1,
    4, 3, 4, 3,
    2, 1, 2, 1,
}, 0)
local flat_grad = sm.grad(function(value)
    return sm.nn.functional.pad(value, { 1, 1, 1, 1 }, { mode = "reflect" }):sum()
end)(x)
assert(flat_grad:shape()[1] == 1 and flat_grad:shape()[2] == 2 and flat_grad:shape()[3] == 2
    and flat_grad:shape()[4] == 1)
check.fails("dense numeric array", function() sm.nn.pad(x, { 1, "x" }) end)
check.fails("even positive number", function() sm.nn.pad(x, { 1 }) end)
check.fails("non-negative exact integers", function() sm.nn.pad(x, { -1, 1 }) end)
check.fails("exceeds the tensor's spatial dimensions", function() sm.nn.pad(x, { 1, 1, 1, 1, 1, 1, 1, 1 }) end)
check.fails("pad mode must be", function() sm.nn.pad(x, { 1, 1 }, { mode = "bogus" }) end)
check.fails("pad value is only valid in constant mode", function()
    sm.nn.pad(x, { 1, 1 }, { mode = "reflect", value = 0 })
end)
check.fails("unknown pad option", function() sm.nn.pad(x, { 1, 1 }, { extra = true }) end)
print("PASS ZeroPad2d, ConstantPad2d, functional pad modes, and ChannelShuffle")
