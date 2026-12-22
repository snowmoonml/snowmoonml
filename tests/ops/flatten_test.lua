-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, options)
assert(x:contiguous() == x)
local transposed = x:transpose(1, 2)
local packed = transposed:contiguous()
assert(packed ~= transposed and packed:shape()[1] == 3 and packed:shape()[2] == 2)
check.tensor(packed:to("cpu"), { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
check.gradient(function(t) return t:transpose(1, 2):contiguous():sum() * 2 end, { x:clone() })

check.tensor(sm.flatten(x):to("cpu"), { 6 }, { 1, 2, 3, 4, 5, 6 })
check.tensor(x:flatten():to("cpu"), { 6 }, { 1, 2, 3, 4, 5, 6 })
local four = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2 }, options)
check.tensor(sm.flatten(four, 2, 3):to("cpu"), { 1, 4, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
check.tensor(sm.flatten(four, 2, -2):to("cpu"), { 1, 4, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
check.tensor(sm.tensor({ 3 }, nil, options):flatten(-1):to("cpu"), { 1 }, { 3 })
check.tensor(sm.flatten(transposed):to("cpu"), { 6 }, { 1, 4, 2, 5, 3, 6 })
check.gradient(function(t) return sm.flatten(t):sum() end, { x:clone() })
check.fails("start axis cannot exceed end axis", function() sm.flatten(four, 3, 2) end)
check.fails("out of range", function() sm.flatten(four, 5) end)

local squeezed = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 1, 2 }, options)
check.tensor(squeezed:squeeze():to("cpu"), { 2, 2 }, { 1, 2, 3, 4 })
check.tensor(sm.squeeze(squeezed, 1):to("cpu"), { 2, 1, 2 }, { 1, 2, 3, 4 })
check.tensor(squeezed:squeeze(2):to("cpu"), { 1, 2, 1, 2 }, { 1, 2, 3, 4 })
check.tensor(squeezed:squeeze(-1):to("cpu"), { 1, 2, 1, 2 }, { 1, 2, 3, 4 })
check.tensor(squeezed:squeeze(-2):to("cpu"), { 1, 2, 2 }, { 1, 2, 3, 4 })
check.fails("dimension out of range", function() squeezed:squeeze(9) end)

local vector = sm.tensor({ 1, 2, 3 }, nil, options)
check.tensor(vector:unsqueeze(1):to("cpu"), { 1, 3 }, { 1, 2, 3 })
check.tensor(vector:unsqueeze(2):to("cpu"), { 3, 1 }, { 1, 2, 3 })
check.tensor(sm.unsqueeze(vector, -1):to("cpu"), { 3, 1 }, { 1, 2, 3 })
check.tensor(vector:unsqueeze(1):unsqueeze(1):to("cpu"), { 1, 1, 3 }, { 1, 2, 3 })
check.fails("out of range", function() vector:unsqueeze(0) end)
check.fails("out of range", function() vector:unsqueeze(4) end)

local leaf = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2 }, options):requires_grad_()
leaf:unsqueeze(1):squeeze(1):sum():backward()
check.tensor(leaf.grad, { 1, 2, 2 }, { 1, 1, 1, 1 })
leaf:zero_grad()
leaf:squeeze(1):sum():backward()
check.tensor(leaf.grad, { 1, 2, 2 }, { 1, 1, 1, 1 })

local compiled = sm.jit(function(t)
    return t:flatten():reshape({ 2, 3 }):unsqueeze(1):squeeze(1):transpose(1, 2):contiguous()
end)
check.tensor(compiled(x):to("cpu"), { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
print("PASS " .. device .. " contiguous, flatten, squeeze, and unsqueeze")
