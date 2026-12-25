-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local flags = sm.tensor({ 1, 1, 0, 0 }, { 4 }, { dtype = "bool" })
assert(flags:logical_xor_(sm.tensor({ 1, 0, 1, 0 }, { 4 }, { dtype = "bool" })) == flags)
check.tensor(flags:cast("float32"), { 4 }, { 0, 1, 1, 0 }, 0)
local flags2 = sm.tensor({ 1, 0 }, { 2 }, { dtype = "bool" })
assert(sm.logical_xor_(flags2, sm.tensor({ 1, 1 }, { 2 }, { dtype = "bool" })) == flags2)
check.tensor(flags2:cast("float32"), { 2 }, { 0, 1 }, 0)

local left = sm.tensor({ 3, 5 }, { 2 })
assert(left:hypot_(sm.tensor({ 4, 12 }, { 2 })) == left)
check.tensor(left, { 2 }, { 5, 13 }, 1e-6)
local left2 = sm.tensor({ 3, 4 }, { 2 })
assert(sm.hypot_(left2, sm.tensor({ 4, 4 }, { 2 })) == left2)
check.tensor(left2, { 2 }, { 5, math.sqrt(32) }, 1e-6)

local start = sm.tensor({ 0, 10 }, { 2 })
assert(start:lerp_(sm.tensor({ 10, 20 }, { 2 }), 0.25) == start)
check.tensor(start, { 2 }, { 2.5, 12.5 }, 1e-6)
local start2 = sm.tensor({ 0, 10 }, { 2 })
assert(sm.lerp_(start2, sm.tensor({ 20, 20 }, { 2 }), 0.5) == start2)
check.tensor(start2, { 2 }, { 10, 15 }, 1e-6)

local base = sm.tensor({ 1, 2 }, { 2 })
assert(base:addcmul_(sm.tensor({ 2, 3 }, { 2 }), sm.tensor({ 4, 5 }, { 2 }), 2) == base)
check.tensor(base, { 2 }, { 17, 32 }, 0)
local base2 = sm.tensor({ 1, 2 }, { 2 })
assert(sm.addcmul_(base2, sm.tensor({ 2, 2 }, { 2 }), sm.tensor({ 3, 3 }, { 2 }), 0.5) == base2)
check.tensor(base2, { 2 }, { 4, 5 }, 0)

local divisor = sm.tensor({ 4, 8 }, { 2 })
assert(divisor:addcdiv_(sm.tensor({ 8, 16 }, { 2 }), sm.tensor({ 2, 4 }, { 2 }), 2) == divisor)
check.tensor(divisor, { 2 }, { 12, 16 }, 0)
local divisor2 = sm.tensor({ 2, 4 }, { 2 })
assert(sm.addcdiv_(divisor2, sm.tensor({ 8, 8 }, { 2 }), sm.tensor({ 2, 2 }, { 2 }), 0.5) == divisor2)
check.tensor(divisor2, { 2 }, { 4, 6 }, 0)

local bf = sm.cast(sm.tensor({ 3, 4 }, { 2 }), "bfloat16")
assert(bf:hypot_(sm.cast(sm.tensor({ 4, 4 }, { 2 }), "bfloat16")):dtype() == "bfloat16")
check.fails("hypot expects a tensor", function() sm.hypot_(sm.tensor({ 1 }, { 1 }), "bad") end)
print("PASS in-place logical_xor_/hypot_/lerp_/addcmul_/addcdiv_")
