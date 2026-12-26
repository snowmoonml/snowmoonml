-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ -2, 3, 4 }, { 3 })
local other = sm.tensor({ 1, 2, 3 }, { 3 })
check.tensor(values:absolute(), { 3 }, { 2, 3, 4 }, 0)
check.tensor(values:negative(), { 3 }, { 2, -3, -4 }, 0)
check.tensor(values:multiply(other), { 3 }, { -2, 6, 12 }, 0)
check.tensor(values:subtract(other), { 3 }, { -3, 1, 1 }, 0)
check.tensor(values:divide(other), { 3 }, { -2, 1.5, 4 / 3 }, 1e-6)
check.tensor(values:true_divide(other), { 3 }, { -2, 1.5, 4 / 3 }, 1e-6)
check.tensor(values:power(2), { 3 }, { 4, 9, 16 }, 0)
assert(values:amin():get() == -2 and values:amax():get() == 4)
check.tensor(values:amin(1, true), { 1 }, { -2 }, 0)
assert(values:amax():get() == 4)
local mask = values:isin(sm.tensor({ -2, 4 }, { 2 }))
check.tensor(mask:cast("float32"), { 3 }, { 1, 0, 1 }, 0)
local mask_inverted = values:isin(sm.tensor({ -2, 4 }, { 2 }), { invert = true })
check.tensor(mask_inverted:cast("float32"), { 3 }, { 0, 1, 0 }, 0)
check.fails("isin expects tensors", function() values:isin(nil) end)
print("PASS alias Tensor methods isin/amin/amax/absolute/multiply/subtract/divide/true_divide/negative/power")
