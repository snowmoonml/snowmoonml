-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local grid = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
check.tensor(sm.unflatten(grid, 2, { 1, 3 }), { 2, 1, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
check.tensor(grid:unflatten(1, { 2, 1 }), { 2, 1, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
check.tensor(sm.unflatten(sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 6 }), 2, { 2, 3 }),
    { 1, 2, 3 }, { 1, 2, 3, 4, 5, 6 }, 0)
check.fails("must multiply to the selected axis extent", function() sm.unflatten(grid, 2, { 2, 2 }) end)
check.fails("non-empty dense array", function() sm.unflatten(grid, 2, {}) end)
check.fails("axis is out of range", function() sm.unflatten(grid, 3, { 1 }) end)

local values = sm.tensor({ 10, 20, 30, 40 }, { 2, 2 })
local indices = sm.indices({ 1, 4, 2 }, { 3 })
check.tensor(sm.take(values, indices), { 3 }, { 10, 40, 20 }, 0)
check.tensor(values:take(indices), { 3 }, { 10, 40, 20 }, 0)
local matrix_indices = sm.indices({ 1, 3, 2, 4 }, { 2, 2 })
check.tensor(sm.take(values, matrix_indices), { 2, 2 }, { 10, 30, 20, 40 }, 0)
local take_grad = sm.grad(function(x) return sm.take(x, sm.indices({ 1, 1, 2 }, { 3 })):sum() end)(values)
check.tensor(take_grad, { 2, 2 }, { 2, 1, 0, 0 }, 0)
check.fails("int32 or int64", function() sm.take(values, sm.tensor({ 1, 2 }, { 2 })) end)

local point = sm.tensor({ -0.5, 0, 0.5 }, { 3 })
check.tensor(sm.atanh(point), { 3 }, { 0.5 * math.log(1 / 3), 0, 0.5 * math.log(3) }, 1e-6)
check.tensor(point:atanh(), { 3 }, { 0.5 * math.log(1 / 3), 0, 0.5 * math.log(3) }, 1e-6)
local gx = sm.grad(function(x) return sm.atanh(x):sum() end)(point)
for index = 1, 3 do
    local v = point:get(index)
    assert(math.abs(gx:get(index) - 1 / (1 - v * v)) < 1e-5)
end
local inplace = sm.tensor({ 0.5 }, { 1 })
assert(inplace:atanh_() == inplace)
assert(math.abs(inplace:get(1) - 0.5 * math.log(3)) < 1e-6)

local unfold = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
local patches = sm.nn.Unfold({ 2, 2 })(unfold)
local function_patches = sm.nn.unfold(unfold, { 2, 2 })
check.tensor(patches, { 1, 1, 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
check.tensor(function_patches, { 1, 1, 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
local rebuilt = sm.nn.Fold({ 2, 2 }, { 2, 2 })(patches)
local function_rebuilt = sm.nn.fold(patches, { 2, 2 }, { 2, 2 })
check.tensor(rebuilt, { 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
check.tensor(function_rebuilt, { 1, 2, 2, 1 }, { 1, 2, 3, 4 }, 0)
print("PASS unflatten, take, atanh, and Unfold/Fold aliases, gradients, validation")
