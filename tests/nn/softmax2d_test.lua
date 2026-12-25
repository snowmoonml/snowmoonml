-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({
    1, 2, 3, 4, 5, 6, 7, 8,
}, { 1, 2, 2, 2 })
local softmax2d = sm.nn.Softmax2d()
local output = softmax2d(input)
assert(output:shape()[1] == 1 and output:shape()[2] == 2 and output:shape()[3] == 2 and output:shape()[4] == 2)
local sums = output:sum(4, false)
assert((sums - 1):abs():max():get() < 1e-6)
local log_output = sm.nn.LogSoftmax2d()(input)
local exp_sums = log_output:exp():sum(4, false)
assert((exp_sums - 1):abs():max():get() < 1e-6)
local grad = sm.grad(function(value)
    return sm.nn.Softmax2d()(value):sum()
end)(input)
assert(grad:shape()[1] == 1 and grad:isfinite():all():get())
assert(sm.nn.Softmax2d()(input:cast("bfloat16")):dtype() == "bfloat16")
check.fails("expects {..., height, width, channels} input", function()
    sm.nn.Softmax2d()(sm.ones({ 2, 3 }))
end)
check.fails("expects {..., height, width, channels} input", function()
    sm.nn.LogSoftmax2d()(sm.ones({ 2, 3 }))
end)
print("PASS Softmax2d and LogSoftmax2d modules")
