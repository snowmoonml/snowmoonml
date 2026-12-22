-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local vector = sm.tensor({ 1, 2 })
check.tensor(x:matmul(x:transpose(1, 2)), { 2, 2 }, { 5, 11, 11, 25 })
check.tensor(x:transpose(1, 2):matmul(vector), { 2 }, { 7, 10 })
check.tensor(vector:matmul(x), { 2 }, { 7, 10 })
check.tensor(vector:matmul(vector), {}, { 5 })

local left = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 1, 2, 2 })
local right = sm.tensor({ 1, 0, 0, 1, 1, 1 }, { 1, 3, 2, 1 })
check.tensor(sm.matmul(left, right), { 2, 3, 2, 1 }, { 1, 3, 2, 4, 3, 7, 5, 7, 6, 8, 11, 15 })
check.tensor(sm.matmul(sm.tensor({}, { 2, 0 }), sm.tensor({}, { 0, 3 })), { 2, 3 }, { 0, 0, 0, 0, 0, 0 })
check.tensor(sm.matmul(sm.tensor({}, { 2, 0 }), sm.tensor({}, { 0, 0 })), { 2, 0 }, {})
check.fails("inner dimensions", function() sm.matmul(x, sm.tensor({ 1, 2, 3 })) end)
check.fails("at least one dimension", function() sm.matmul(sm.tensor({ 1 }, {}), x) end)
check.gradient(sm.matmul, { left, right })
check.gradient(sm.matmul, { vector, sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 }) })
check.gradient(sm.matmul, { vector, sm.tensor({ 3, 4 }) })
check.gradient(function(a, b) return a:transpose(1, 2):matmul(b) end, { x, vector })
check.gradient(sm.matmul, { sm.tensor({}, { 2, 0 }), sm.tensor({}, { 0, 3 }) })
