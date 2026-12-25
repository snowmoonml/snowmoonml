-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local mask = sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }, { dtype = "bool" })
assert(values:masked_fill_(mask, 9) == values)
check.tensor(values, { 2, 2 }, { 9, 2, 3, 9 }, 0)
sm.masked_fill_(values, mask, 0)
check.tensor(values, { 2, 2 }, { 0, 2, 3, 0 }, 0)

local letters = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local scatter_mask = sm.tensor({ 0, 1, 1, 0 }, { 2, 2 }, { dtype = "bool" })
local source = sm.tensor({ 7, 8 }, { 2 })
assert(letters:masked_scatter_(scatter_mask, source) == letters)
check.tensor(letters, { 2, 2 }, { 1, 7, 8, 4 }, 0)
sm.masked_scatter_(letters, mask, sm.tensor({ 5, 6 }, { 2 }))
check.tensor(letters, { 2, 2 }, { 5, 7, 8, 6 }, 0)

local bools = sm.tensor({ 1, 0, 1 }, { 3 }, { dtype = "bool" })
assert(bools:logical_not_() == bools)
check.tensor(bools:cast("float32"), { 3 }, { 0, 1, 0 }, 0)
sm.logical_not_(bools)
check.tensor(bools:cast("float32"), { 3 }, { 1, 0, 1 }, 0)

local squares = sm.tensor({ -2, 3, 4 }, { 3 })
assert(squares:square_() == squares)
check.tensor(squares, { 3 }, { 4, 9, 16 }, 0)
sm.square_(squares)
check.tensor(squares, { 3 }, { 16, 81, 256 }, 0)

local roots = sm.tensor({ 4, 16, 0.25 }, { 3 })
assert(roots:rsqrt_() == roots)
check.tensor(roots, { 3 }, { 0.5, 0.25, 2 }, 1e-6)
sm.rsqrt_(roots)
check.tensor(roots, { 3 }, { math.sqrt(2), 2, math.sqrt(0.5) }, 1e-6)

local bf = sm.cast(sm.tensor({ 2, 4 }, { 2 }), "bfloat16")
assert(bf:square_():dtype() == "bfloat16")
check.tensor(bf:cast("float32"), { 2 }, { 4, 16 }, 0)
check.fails("masked_fill expects a mask tensor", function() sm.masked_fill_(values, nil, 1) end)
check.fails("masked_scatter expects a mask tensor", function() values:masked_scatter_(nil, source) end)
print("PASS in-place masked_fill_/masked_scatter_/logical_not_/square_/rsqrt_")
