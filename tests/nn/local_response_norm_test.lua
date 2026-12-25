-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ 1, 2, 3 }, { 3 })
local settings = { size = 3, alpha = 3, beta = 1, k = 1 }
check.tensor(sm.nn.local_response_norm(values, settings), { 3 }, { 1 / 6, 2 / 15, 3 / 14 }, 1e-6)
local module = sm.nn.LocalResponseNorm(3, { alpha = 3, beta = 1, k = 1 })
check.tensor(module(values), { 3 }, { 1 / 6, 2 / 15, 3 / 14 }, 1e-6)
local batch = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local actual = sm.nn.local_response_norm(batch, { size = 3, alpha = 3, beta = 1, k = 1 })
assert(actual:shape()[1] == 2 and actual:shape()[2] == 3)
local gradient = sm.grad(function(value)
    return sm.nn.local_response_norm(value, { size = 3, alpha = 3, beta = 1, k = 1 }):sum()
end)(values)
assert(gradient:shape()[1] == 3 and gradient:isfinite():all():get())
assert(sm.nn.local_response_norm(values:cast("bfloat16"), settings):dtype() == "bfloat16")
check.fails("size must be a positive exact integer", function() sm.nn.local_response_norm(values, { size = 0 }) end)
check.fails("unknown LocalResponseNorm option", function() sm.nn.local_response_norm(values, { size = 3, extra = 1 }) end)
check.fails("alpha must be finite and non-negative", function()
    sm.nn.local_response_norm(values, { size = 3, alpha = -1 })
end)
check.fails("k must be positive", function() sm.nn.local_response_norm(values, { size = 3, k = 0 }) end)
check.fails("expects at least one axis", function()
    sm.nn.local_response_norm(sm.tensor({ 1 }, {}), { size = 3 })
end)
print("PASS local_response_norm and LocalResponseNorm module")
