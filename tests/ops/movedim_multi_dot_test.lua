-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local cube = sm.tensor({
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
}, { 2, 3, 4 })
local moved = sm.movedim(cube, 1, 3)
assert(moved:shape()[1] == 3 and moved:shape()[2] == 4 and moved:shape()[3] == 2)
assert((moved - cube:permute({ 2, 3, 1 })):abs():max():get() == 0)
local negative = sm.movedim(cube, -3, -1)
assert((negative - moved):abs():max():get() == 0)
local multi = sm.movedim(cube, { 1, 3 }, { 2, 1 })
assert((multi - cube:permute({ 3, 1, 2 })):abs():max():get() == 0)
local alias = sm.moveaxis(cube, 1, 3)
assert((alias - moved):abs():max():get() == 0)
local swapped = sm.swapaxes(cube, 1, 3)
assert((swapped - cube:transpose(1, 3)):abs():max():get() == 0)
local swapped_alias = sm.swapdims(cube, 1, 3)
assert((swapped_alias - cube:transpose(1, 3)):abs():max():get() == 0)
local moved_grad = sm.grad(function(value) return sm.movedim(value, 1, 3):sum() end)(cube)
assert(moved_grad:shape()[1] == 2 and moved_grad:shape()[2] == 3 and moved_grad:shape()[3] == 4
    and moved_grad:isfinite():all():get())
assert(sm.movedim(cube, { 1, 2 }, { 2, 1 }):shape()[1] == 3
    and sm.movedim(cube, { 1, 2 }, { 2, 1 }):shape()[2] == 2)
check.fails("source axes must be unique", function() sm.movedim(cube, { 1, 1 }, { 2, 3 }) end)
check.fails("destination axes must be unique", function() sm.movedim(cube, { 1, 2 }, { 3, 3 }) end)
check.fails("lengths must match", function() sm.movedim(cube, { 1, 2 }, { 2 }) end)
check.fails("axis is out of range", function() sm.movedim(cube, 4, 1) end)
check.fails("both be axes or both be dense arrays", function() sm.movedim(cube, 1, { 2 }) end)

local a = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local b = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 3, 4 })
local c = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 4, 2 })
local product = sm.linalg.multi_dot({ a, b, c })
local expected = a:matmul(b):matmul(c)
assert(product:shape()[1] == 2 and product:shape()[2] == 2)
assert((product - expected):abs():max():get() < 1e-5)
local product64 = sm.linalg.multi_dot({ a:cast("float64"), b:cast("float64"), c:cast("float64") })
assert(product64:dtype() == "float64"
    and (product64:cast("float32") - expected):abs():max():get() < 1e-5)
local dot_grad = sm.grad(function(x, y, z)
    return sm.linalg.multi_dot({ x, y, z }):sum()
end)(a, b, c)
assert(dot_grad:shape()[1] == 2 and dot_grad:shape()[2] == 3 and dot_grad:isfinite():all():get())
check.fails("at least two matrices", function() sm.linalg.multi_dot({ a }) end)
check.fails("inner dimensions must match", function() sm.linalg.multi_dot({ a, a }) end)
check.fails("two-dimensional matrices", function() sm.linalg.multi_dot({ a, sm.ones({ 3 }) }) end)
check.fails("share device and dtype", function() sm.linalg.multi_dot({ a, b:cast("float64") }) end)
print("PASS movedim/moveaxis/swapaxes/swapdims and linalg.multi_dot")
