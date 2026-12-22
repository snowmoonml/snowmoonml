-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local broadcast = require("tests.fixtures.broadcast")
local left = sm.tensor(broadcast.left, { 3, 1 }):requires_grad_()
local right = sm.tensor(broadcast.right, { 1, 4 }):requires_grad_()
local result = left + right
check.tensor(result, { 3, 4 }, broadcast.sum)
result:sum():backward()
check.tensor(left.grad, { 3, 1 }, broadcast.left_gradient)
check.tensor(right.grad, { 1, 4 }, broadcast.right_gradient)

check.elementwise("add", { 1, 2, 3 }, { 2 }, { 3, 4, 5 })
local rows = sm.tensor({ 1, 2 }, { 2, 1 })
local columns = sm.tensor({ 10, 20, 30 })
check.tensor(rows + columns, { 2, 3 }, { 11, 21, 31, 12, 22, 32 })
check.tensor(1 + columns * 2 - 3, { 3 }, { 18, 38, 58 })
check.tensor(-columns / 10, { 3 }, { -1, -2, -3 })
check.tensor(rows ^ 2, { 2, 1 }, { 1, 4 })
check.tensor(sm.add(sm.tensor({}, { 2, 0 }), sm.tensor({ 1 })), { 2, 0 }, {})
check.fails("cannot broadcast", function() return rows + sm.tensor({}, { 0, 3 }) end)
check.fails("expects a tensor", function() return sm.add({}, 1) end)
check.fails("wrong number", function() return sm.add(columns, 1, 2) end)

local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local transposed = matrix:transpose(1, 2)
assert(transposed:add_(matrix) == transposed)
check.tensor(matrix, { 2, 2 }, { 2, 5, 5, 8 })
assert(matrix:version() == 1 and transposed:version() == 1)
check.fails("would change the shape", function() rows:add_(columns) end)
check.fails("tensor destination", function() sm.add_(1, columns) end)
check.tensor(rows, { 2, 1 }, { 1, 2 })
assert(rows:version() == 0)
check.gradient(sm.add, { rows, columns })
