-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.tensor(sm.geomspace(1, 100, 5, { dtype = "float64" }), { 5 },
    { 1, math.sqrt(10), 10, 10 * math.sqrt(10), 100 }, 1e-10)
check.tensor(sm.geomspace(-1, -100, 5, { dtype = "float64" }), { 5 },
    { -1, -math.sqrt(10), -10, -10 * math.sqrt(10), -100 }, 1e-10)
check.tensor(sm.geomspace(1, 100, 4, { dtype = "float64", endpoint = false }), { 4 },
    { 1, 100 ^ (1 / 4), 100 ^ (1 / 2), 100 ^ (3 / 4) }, 1e-10)
check.tensor(sm.geomspace(2, 8, 4, { dtype = "float64" }), { 4 },
    { 2, 2 * 4 ^ (1 / 3), 2 * 4 ^ (2 / 3), 8 }, 1e-10)
check.tensor(sm.geomspace(2, 2, 3, { dtype = "float64" }), { 3 }, { 2, 2, 2 }, 0)
assert(sm.geomspace(1, 100, 0):shape()[1] == 0)
assert(math.abs(sm.geomspace(1, 100, 1):get(1) - 1) == 0)
local shorthand = sm.geomspace(1, 100, { dtype = "float64" })
assert(shorthand:shape()[1] == 100 and math.abs(shorthand:get(1) - 1) < 1e-12
    and math.abs(shorthand:get(100) - 100) < 1e-9)
local half = sm.geomspace(1, 9, 3, { dtype = "float16" })
assert(half:dtype() == "float16")
local tracked = sm.geomspace(1, 9, 3, { requires_grad = true })
assert(tracked:requires_grad())
tracked:sum():backward()
check.tensor(tracked.grad, { 3 }, { 1, 1, 1 })
check.fails("start must be a finite number", function() sm.geomspace(0 / 0, 1, 2) end)
check.fails("stop must be a finite number", function() sm.geomspace(1, math.huge, 2) end)
check.fails("must be nonzero", function() sm.geomspace(0, 1, 2) end)
check.fails("must be nonzero", function() sm.geomspace(1, 0, 2) end)
check.fails("must have the same sign", function() sm.geomspace(-1, 1, 2) end)
check.fails("steps must be a non-negative integer", function() sm.geomspace(1, 10, -1) end)
check.fails("floating-point dtype", function() sm.geomspace(1, 10, 2, { dtype = "int64" }) end)
check.fails("endpoint must be a boolean", function() sm.geomspace(1, 10, 2, { endpoint = 1 }) end)
check.fails("unknown geomspace option", function() sm.geomspace(1, 10, 2, { extra = true }) end)
print("PASS geomspace values, signed sequences, endpoint, options, dtype, gradients, and validation")
