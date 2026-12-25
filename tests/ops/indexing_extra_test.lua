-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local base = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { requires_grad = true })
local index = sm.indices({ 2, 2 }, { 2 })
local source = sm.tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 }, { requires_grad = true })
local added = sm.index_add(base, 1, index, source)
check.tensor(added, { 2, 3 }, { 1, 2, 3, 54, 75, 96 }, 0)
check.tensor(base:index_add(1, index, source, { alpha = 2 }), { 2, 3 },
    { 1, 2, 3, 104, 145, 186 }, 0)
local grad_base, grad_source = sm.grad(function(a, b)
    return sm.index_add(a, 1, index, b):sum()
end, { argnums = { 1, 2 } })(base, source)
check.tensor(grad_base, { 2, 3 }, { 1, 1, 1, 1, 1, 1 }, 0)
check.tensor(grad_source, { 2, 3 }, { 1, 1, 1, 1, 1, 1 }, 0)
local inplace = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local inplace_source = sm.tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 })
assert(inplace:index_add_(1, index, inplace_source) == inplace)
check.tensor(inplace, { 2, 3 }, { 1, 2, 3, 54, 75, 96 }, 0)
local inplace2 = sm.tensor({ 1, 2, 3 }, { 3 })
assert(sm.index_add_(inplace2, 1, sm.indices({ 2, 2 }, { 2 }), sm.tensor({ 4, 5 }, { 2 })) == inplace2)
check.tensor(inplace2, { 3 }, { 1, 11, 3 }, 0)

local copy_base = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local copy_source = sm.tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 })
check.tensor(sm.index_copy(copy_base, 1, sm.indices({ 2, 1 }, { 2 }), copy_source), { 2, 3 },
    { 40, 50, 60, 10, 20, 30 }, 0)
check.tensor(copy_base:index_copy(1, sm.indices({ 2, 1 }, { 2 }), copy_source), { 2, 3 },
    { 40, 50, 60, 10, 20, 30 }, 0)
local copy_inplace = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
assert(sm.index_copy_(copy_inplace, 1, sm.indices({ 1 }, { 1 }), sm.tensor({ 7, 8, 9 }, { 1, 3 })) == copy_inplace)
check.tensor(copy_inplace, { 2, 3 }, { 7, 8, 9, 4, 5, 6 }, 0)
local copy_inplace2 = sm.tensor({ 1, 2 }, { 2 })
assert(copy_inplace2:index_copy_(1, sm.indices({ 2 }, { 1 }), sm.tensor({ 9 }, { 1 })) == copy_inplace2)
check.tensor(copy_inplace2, { 2 }, { 1, 9 }, 0)

local fill_base = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
check.tensor(sm.index_fill(fill_base, 2, sm.indices({ 1, 3 }, { 2 }), 0), { 2, 3 },
    { 0, 2, 0, 0, 5, 0 }, 0)
check.tensor(fill_base:index_fill(1, sm.indices({ 2 }, { 1 }), 9), { 2, 3 },
    { 1, 2, 3, 9, 9, 9 }, 0)
check.fails("indices must be int32 or int64", function()
    sm.index_add(base, 1, sm.tensor({ 1, 2 }, { 2 }), source)
end)
check.fails("source shape does not match input", function()
    sm.index_copy(base, 1, index, sm.tensor({ 1, 2, 3 }, { 1, 3 }))
end)
check.fails("index_fill value must be a scalar number or boolean", function()
    sm.index_fill(base, 1, index, "x")
end)
print("PASS index_add/index_copy/index_fill in-place/out-of-place methods, gradients, validation")
