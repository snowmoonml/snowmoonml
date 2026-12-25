-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequence = sm.tensor({ 1, 4, 9, 16 }, { 4 })
check.tensor(sm.diff(sequence), { 3 }, { 3, 5, 7 }, 0)
check.tensor(sm.diff(sequence, { n = 2 }), { 2 }, { 2, 2 }, 0)
assert(sm.diff(sequence, { n = 4 }):shape()[1] == 0)
local matrix = sm.tensor({ 1, 2, 4, 8, 3, 5, 7, 9 }, { 2, 4 })
check.tensor(sm.diff(matrix, { axis = 2 }), { 2, 3 }, { 1, 2, 4, 2, 2, 2 }, 0)
check.tensor(sm.diff(matrix, { axis = 1 }), { 1, 4 }, { 2, 3, 3, 1 }, 0)
assert(sm.diff(sequence:cast("bfloat16")):dtype() == "bfloat16")
local gradient = sm.grad(function(value) return sm.diff(value):sum() end)(sequence)
assert(gradient:shape()[1] == 4 and gradient:isfinite():all():get())
check.fails("unknown diff option", function() sm.diff(sequence, { extra = 1 }) end)
check.fails("n must be a positive", function() sm.diff(sequence, { n = 0 }) end)
check.fails("axis is out of range", function() sm.diff(sequence, { axis = 2 }) end)

local vector = sm.tensor({ 1, 2 }, { 2 })
check.tensor(sm.tile(vector, 3), { 6 }, { 1, 2, 1, 2, 1, 2 }, 0)
local grid = sm.tensor({ 1, 2 }, { 1, 2 })
check.tensor(sm.tile(grid, { 2, 2 }), { 2, 4 }, { 1, 2, 1, 2, 1, 2, 1, 2 }, 0)
assert(sm.tile(vector, 0):shape()[1] == 0 and sm.tile(grid, { 2, 0 }):shape()[2] == 0)
local tile_grad = sm.grad(function(value) return sm.tile(value, { 2, 2 }):sum() end)(grid)
assert(tile_grad:shape()[1] == 1 and tile_grad:shape()[2] == 2 and tile_grad:isfinite():all():get())
check.fails("length must match input rank", function() sm.tile(grid, { 2 }) end)
check.fails("non-negative exact integer", function() sm.tile(vector, -1) end)

local columns = sm.unbind(matrix)
assert(#columns == 4 and columns[1]:shape()[1] == 2 and columns[1]:get(2) == 3)
local rows = sm.unbind(matrix, 1)
assert(#rows == 2 and rows[2]:shape()[1] == 4 and rows[2]:get(1) == 3)
assert(#sm.unbind(matrix, -1) == 4)
local unbind_grad = sm.grad(function(value)
    local total = value:sum()
    for _, piece in ipairs(sm.unbind(value)) do total = total + piece:sum() end
    return total
end)(matrix)
assert(unbind_grad:shape()[1] == 2 and unbind_grad:isfinite():all():get())
check.fails("unbind axis out of range", function() sm.unbind(matrix, 3) end)
print("PASS diff, tile, and unbind operations")
