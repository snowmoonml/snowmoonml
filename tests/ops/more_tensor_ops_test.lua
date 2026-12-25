-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local elements = sm.tensor({ 1, 2, 3, 4 }, { 4 })
local mask = sm.isin(elements, sm.tensor({ 2, 4 }, { 2 }))
assert(mask:dtype() == "bool" and mask:shape()[1] == 4)
check.tensor(mask:cast("float32"), { 4 }, { 0, 1, 0, 1 }, 0)
local grid = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local grid_mask = sm.isin(grid, sm.tensor({ 1, 4 }, { 2 }))
check.tensor(grid_mask:cast("float32"), { 2, 2 }, { 1, 0, 0, 1 }, 0)
local bf_mask = sm.isin(sm.cast(elements, "bfloat16"), sm.cast(sm.tensor({ 2 }, { 1 }), "bfloat16"))
check.tensor(bf_mask:cast("float32"), { 4 }, { 0, 1, 0, 0 }, 0)
local empty_mask = sm.isin(elements, sm.tensor({}, { 0 }))
check.tensor(empty_mask:cast("float32"), { 4 }, { 0, 0, 0, 0 }, 0)
check.fails("isin expects tensors", function() sm.isin(elements, nil) end)

check.tensor(sm.row_stack({ sm.tensor({ 1, 2 }, { 2 }), sm.tensor({ 3, 4 }, { 2 }) }),
    { 2, 2 }, { 1, 2, 3, 4 }, 0)
check.tensor(sm.column_stack({ sm.tensor({ 1, 2 }, { 2 }), sm.tensor({ 3, 4 }, { 2 }) }),
    { 2, 2 }, { 1, 3, 2, 4 }, 0)
check.tensor(sm.column_stack({ sm.tensor({ 1, 2 }, { 2, 1 }), sm.tensor({ 3, 4 }, { 2, 1 }) }),
    { 2, 2 }, { 1, 3, 2, 4 }, 0)
check.fails("column_stack tensors must share rank", function()
    sm.column_stack({ sm.tensor({ 1, 2 }, { 2 }), sm.tensor({ 1, 2 }, { 1, 2 }) })
end)

local scalar = sm.sum(sm.tensor({ 5 }, { 1 }))
local one = sm.atleast_1d(scalar)
assert(one:shape()[1] == 1 and one:get(1) == 5)
assert(scalar:atleast_1d():shape()[1] == 1)
local vector = sm.tensor({ 1, 2 }, { 2 })
assert(sm.atleast_1d(vector) == vector)
local row = sm.atleast_2d(vector)
assert(row:shape()[1] == 1 and row:shape()[2] == 2)
assert(vector:atleast_2d():shape()[1] == 1)
local scalar2d = sm.atleast_2d(scalar)
assert(scalar2d:shape()[1] == 1 and scalar2d:shape()[2] == 1)
assert(sm.atleast_2d(grid) == grid)

local padded = sm.nn.pad(sm.tensor({ 1, 2 }, { 2 }), { { 1, 2 } }, { value = 0 })
check.tensor(padded, { 5 }, { 0, 1, 2, 0, 0 }, 0)
check.fails("pad expects", function() sm.nn.pad(nil, { { 1, 2 } }, { value = 0 }) end)
print("PASS isin, row_stack/column_stack, atleast_1d/2d methods, nn.pad")
