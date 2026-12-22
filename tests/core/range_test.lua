-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local int32 = { device = device, dtype = "int32" }
local fp32 = { device = device, dtype = "float32" }

local zero_based = sm.arange(4, options)
assert(zero_based:dtype() == "int64" and zero_based:device() == device)
assert(zero_based:version() == 0 and not zero_based:requires_grad())
assert(sm.arange(1):device() == "cpu")
check.tensor(zero_based:to("cpu"), { 4 }, { 0LL, 1LL, 2LL, 3LL })
check.tensor(sm.arange(5, -3, -2, options):to("cpu"), { 4 }, { 5LL, 3LL, 1LL, -1LL })
check.tensor(sm.arange(-3, 4, 3, options):to("cpu"), { 3 }, { -3LL, 0LL, 3LL })
check.tensor(sm.arange(0, options), { 0 }, {})
check.tensor(sm.arange(5, 5, options), { 0 }, {})
check.tensor(sm.arange(5, 1, options), { 0 }, {})
check.tensor(sm.arange(1, 5, -1, options), { 0 }, {})

local ids = sm.arange(1, 4, int32)
assert(ids:dtype() == "int32" and ids:device() == device)
check.tensor(ids:to("cpu"), { 3 }, { 1, 2, 3 })
local embedding = sm.nn.Embedding(3, 2, 1337, device)
local expected = embedding(sm.indices({ 1, 2, 3 }, nil, options))
assert((expected - embedding(ids)):abs():max():get() == 0)
check.tensor(sm.arange(2147483646, 2147483648, int32):to("cpu"), { 2 }, { 2147483646, 2147483647 })
check.tensor(sm.arange(-2147483647, -2147483649, -1, int32):to("cpu"), { 2 }, { -2147483647, -2147483648 })
check.tensor(sm.arange(9007199254740993LL, 9007199254740996LL, options):to("cpu"),
    { 3 }, { 9007199254740993LL, 9007199254740994LL, 9007199254740995LL })
local minimum, maximum = -9223372036854775807LL - 1LL, 9223372036854775807LL
check.tensor(sm.arange(minimum, maximum, maximum, options):to("cpu"),
    { 3 }, { minimum, -1LL, maximum - 1LL })
check.tensor(sm.arange(maximum, minimum, minimum, options):to("cpu"),
    { 2 }, { maximum, -1LL })

local fractions = sm.arange(-0.5, 0.5, 0.25, fp32)
assert(fractions:dtype() == "float32")
check.tensor(fractions:to("cpu"), { 4 }, { -0.5, -0.25, 0, 0.25 })
check.tensor(sm.arange(0.5, -0.5, -0.25, fp32):to("cpu"), { 4 }, { 0.5, 0.25, 0, -0.25 })
check.tensor(sm.arange(0.1, 0.4, 0.1, fp32):to("cpu"), { 3 }, { 0.1, 0.2, 0.3 }, 2e-8)
check.tensor(sm.arange(-1e308, 1.5e308, 1e308, fp32):to("cpu"), { 3 }, { -math.huge, 0, math.huge })
check.tensor(sm.arange(1, 0, 0.5, fp32), { 0 }, {})
local bf16 = sm.arange(0, 1, 0.25, { device = device, dtype = "bfloat16" })
assert(bf16:dtype() == "bfloat16")
check.tensor(bf16:to("cpu"), { 4 }, { 0, 0.25, 0.5, 0.75 })
fractions:requires_grad_()
fractions:sum():backward()
check.tensor(fractions.grad:to("cpu"), { 4 }, { 1, 1, 1, 1 })

check.fails("range step must be nonzero", function() sm.arange(1, 4, 0, options) end)
check.fails("range step must be nonzero", function() sm.arange(1LL, 4LL, 0LL, options) end)
check.fails("fractional ranges require an explicit floating dtype", function() sm.arange(0, 1, 0.25, options) end)
check.fails("exact int64", function() sm.arange(2^53, options) end)
check.fails("finite Lua numbers", function() sm.arange(math.huge, fp32) end)
check.fails("finite Lua numbers", function() sm.arange(0, 1, 0 / 0, fp32) end)
check.fails("range values exceed int32", function() sm.arange(2147483648, 2147483649, int32) end)
check.fails("range length exceeds exact integer range", function() sm.arange(minimum, maximum, options) end)
check.fails("unknown tensor option", function() sm.arange(1, { option = true }) end)

print("PASS " .. device .. " half-open ranges, full-width integer arithmetic, and GPT position IDs")
