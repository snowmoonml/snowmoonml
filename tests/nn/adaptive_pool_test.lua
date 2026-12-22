-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local line = tensor({ 1, 2, 3, 4, 5 }, { 1, 1, 5, 1 }):requires_grad_()
local average = sm.nn.AdaptiveAvgPool2d({ 1, 3 })
local result = average(line)
check.tensor(result, { 1, 1, 3, 1 }, { 1.5, 3, 4.5 })
result:sum():backward()
check.tensor(line.grad, { 1, 1, 5, 1 }, { 0.5, 5/6, 1/3, 5/6, 0.5 }, 1e-7)

local peaks = tensor({ 1, 5, 2, 1, 0 }, { 1, 1, 5, 1 }):requires_grad_()
local max = sm.nn.AdaptiveMaxPool2d({ 1, 3 })
local scores = max(peaks)
check.tensor(scores, { 1, 1, 3, 1 }, { 5, 5, 1 })
scores:sum():backward()
check.tensor(peaks.grad, { 1, 1, 5, 1 }, { 0, 2, 0, 1, 0 })

local small = tensor({ 1, 3 }, { 1, 1, 2, 1 }):requires_grad_()
local expanded = sm.nn.AdaptiveAvgPool2d({ [2] = 5 })(small)
check.tensor(expanded, { 1, 1, 5, 1 }, { 1, 1, 2, 3, 3 })
expanded:sum():backward()
check.tensor(small.grad, { 1, 1, 2, 1 }, { 2.5, 2.5 })

local data = {}
for i = 1, 48 do data[i] = i - 24.5 end
local volume = tensor(data, { 1, 2, 3, 4, 2 }):transpose(2, 4):requires_grad_()
local global = sm.nn.AdaptiveAvgPool3d(1)
local pooled = global(volume)
check.tensor(pooled, { 1, 1, 1, 1, 2 }, { -0.5, 0.5 })
pooled:sum():backward()
check.tensor(volume.grad, { 1, 4, 3, 2, 2 }, sm.full({ 48 }, 1/24):to_table({ flat = true }), 1e-7)
local adaptive = sm.nn.AdaptiveMaxPool3d({ [2] = 2, [3] = 3 })
check.gradient(adaptive, { volume:detach() })
local compiled = sm.jit(function(x) return adaptive(x) end)
local expected = adaptive(volume)
check.tensor(compiled(volume), { 1, 4, 2, 3, 2 }, expected:to_table({ flat = true }))
check.tensor(compiled(volume - 1), { 1, 4, 2, 3, 2 }, (expected - 1):to_table({ flat = true }))
check.tensor(average(tensor({}, { 0, 2, 5, 1 })), { 0, 1, 3, 1 }, {})
check.fails("positive spatial extents", function() average(tensor({}, { 1, 0, 3, 1 })) end)
check.fails("positive integer", function() sm.nn.AdaptiveAvgPool3d({ 2, 0, 1 }) end)
check.fails("output axis", function() sm.nn.AdaptiveMaxPool2d({ [3] = 1 }) end)

print("PASS " .. device .. " adaptive pooling, uneven bins, fixed and preserved axes, gradients, and JIT")
