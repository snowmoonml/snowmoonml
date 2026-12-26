-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256, 2^-133, 2^-134, -0.0, math.huge, 0 / 0 },
    { 2, 4 })
local rounded = x:transpose(1, 2):cast("bfloat16")
assert(rounded:dtype() == "bfloat16" and rounded:device() == x:device())
assert(rounded:get(1, 1) == 1 and rounded:get(2, 1) == 1 + 1 / 64 and rounded:get(3, 1) == -1 - 1 / 64)
assert(rounded:get(4, 1) == 2^-133 and rounded:get(1, 2) == 0 and 1 / rounded:get(2, 2) == -math.huge)
assert(rounded:get(3, 2) == math.huge and rounded:get(4, 2) ~= rounded:get(4, 2))
local restored = sm.cast(rounded, "float32")
assert(restored:dtype() == "float32" and restored:get(2, 1) == 1 + 1 / 64 and restored:get(4, 1) == 2^-133)
assert(1 / restored:get(2, 2) == -math.huge and restored:get(4, 2) ~= restored:get(4, 2))

local copy = rounded:cast("bfloat16")
copy:set_(2, 1, 1)
assert(copy:get(1, 1) == 2 and rounded:get(1, 1) == 1)
assert(sm.tensor({}, { 2, 0 }):cast("bfloat16"):numel() == 0)
check.fails("cast requires a dtype", function() x:cast() end)
check.fails("expected dtype", function() x:cast("unsupported") end)

local function objective(value)
    return value:cast("bfloat16"):cast("float32") * 3
end
local function scalar(value)
    return sm.tensor({ value }, {})
end
-- Perturb by an exactly representable BF16 step on either side of the sample.
local step = 0.03125
local numerical = (objective(scalar(1.25 + step)):get() - objective(scalar(1.25 - step)):get()) / (2 * step)
local analytical = sm.grad(objective)(scalar(1.25))
assert(analytical:dtype() == "float32" and analytical:get() == numerical and numerical == 3)

local int32 = sm.tensor({ -1, 2, 3 }, nil, { dtype = "int32" })
check.tensor(int32:cast("float64"), { 3 }, { -1, 2, 3 })
check.tensor(sm.cast(int32, "float32"), { 3 }, { -1, 2, 3 })
local int64 = sm.indices({ 1, 2, 3 })
assert(int64:cast("float64"):dtype() == "float64")
check.tensor(int64:cast("float64"), { 3 }, { 1, 2, 3 })
local narrow = sm.tensor({ 0LL, -3LL, 16777217LL, -9007199254740992LL }, { 2, 2 }, { dtype = "int64" })
local floating = sm.tensor({ 0.5, -2.5, 3, -4 }, { 2, 2 }, { dtype = "float64" })
for _ = 1, 64 do
    check.tensor(narrow:transpose(1, 2):cast("float32"), { 2, 2 }, { 0, 16777216, -3, -9007199254740992 })
    check.tensor(floating:cast("float32"), { 2, 2 }, { 0.5, -2.5, 3, -4 })
end
local bools = sm.tensor({ true, false }, nil, { dtype = "bool" })
check.tensor(bools:cast("float32"), { 2 }, { 1, 0 })
check.tensor(int32:cast("bool"), { 3 }, { true, true, true })
check.tensor(int32:cast("int64"), { 3 }, { -1, 2, 3 })
check.tensor(sm.tensor({ 1.9, -1.9, 2.5 }, nil, { dtype = "float64" }):cast("int32"), { 3 }, { 1, -1, 2 })
