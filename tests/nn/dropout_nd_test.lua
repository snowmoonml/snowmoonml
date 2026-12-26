-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequence = sm.tensor({
    1, 2, 3, 4, 5, 6, 7, 8,
}, { 2, 2, 2 })
local d1 = sm.nn.Dropout1d(0.5, { seed = 42 })
local train = d1(sequence)
assert(train:shape()[1] == 2 and train:shape()[2] == 2 and train:shape()[3] == 2)
local again = sm.nn.Dropout1d(0.5, { seed = 42 })(sequence)
assert((train - again):abs():max():get() == 0)
local eval_input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 })
assert((d1:eval()(eval_input) - eval_input):abs():max():get() == 0)
assert((sm.nn.Dropout1d(0.5):eval()(eval_input) - eval_input):abs():max():get() == 0)
local grad = sm.grad(function(value) return sm.nn.Dropout1d(0.5, { seed = 7 })(value):sum() end)(sequence)
assert(grad:shape()[1] == 2 and grad:isfinite():all():get())
assert(sm.nn.Dropout1d(0.5, { seed = 8 })(sequence:cast("bfloat16")):dtype() == "bfloat16")
check.fails("expects {batch, time, channels} input", function() d1(sm.ones({ 2, 2 })) end)

local image = sm.tensor({
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
}, { 1, 2, 2, 4 })
local d2 = sm.nn.Dropout2d(0.5, { seed = 21 })
local dropped = d2(image)
assert(dropped:shape()[1] == 1 and dropped:shape()[2] == 2 and dropped:shape()[3] == 2
    and dropped:shape()[4] == 4)
-- Each channel is either fully retained (scaled) or fully dropped.
for channel = 1, 4 do
    local first = dropped:get(1, 1, 1, channel)
    local kept = first ~= 0
    for height = 1, 2 do
        for width = 1, 2 do
            local actual = dropped:get(1, height, width, channel)
            if kept then
                assert(math.abs(actual - image:get(1, height, width, channel) * 2) < 1e-5)
            else
                assert(actual == 0)
            end
        end
    end
end
assert((d2:eval()(image) - image):abs():max():get() == 0)
local grad2 = sm.grad(function(value) return sm.nn.Dropout2d(0.5, { seed = 3 })(value):sum() end)(image)
assert(grad2:isfinite():all():get())
assert(sm.nn.Dropout2d(0.5, { seed = 4 })(image:cast("bfloat16")):dtype() == "bfloat16")
check.fails("expects {batch, height, width, channels} input", function() d2(sequence) end)
check.fails("expects a float32, float64, or bfloat16 tensor", function()
    sm.nn.Dropout2d(0.5):eval()(sm.indices({ 1, 2 }, { 1, 1, 1, 2 }))
end)
local volume = sm.ones({ 1, 2, 2, 2, 3 })
local dropped3 = sm.nn.Dropout3d(0.5, { seed = 5 })(volume)
assert(dropped3:shape()[2] == 2 and dropped3:shape()[5] == 3)
for channel = 1, 3 do
    local value = dropped3:get(1, 1, 1, 1, channel)
    for d = 1, 2 do for h = 1, 2 do for w = 1, 2 do
        assert(dropped3:get(1, d, h, w, channel) == value)
    end end end
    assert(value == 0 or math.abs(value - 2) < 1e-6)
end
assert((sm.nn.Dropout3d(0.5, { seed = 6 }):eval()(volume) - volume):abs():max():get() == 0)
assert(sm.nn.Dropout3d(0.5, { seed = 7 })(volume:cast("bfloat16")):dtype() == "bfloat16")
check.fails("expects {batch, depth, height, width, channels} input", function()
    sm.nn.Dropout3d(0.5)(image)
end)
print("PASS Dropout1d/2d/3d channel-wise masks, reproducibility, eval, and gradients")
