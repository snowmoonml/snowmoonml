-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ 1, 2, 3, 4 }, { 4 })
local values, tangents = sm.vmap(function(value)
    return sm.jvp(function(z) return z * z end, { value }, { value })
end, { in_axes = 1, out_axes = 1 })(input)
check.tensor(values, { 4 }, { 1, 4, 9, 16 }, 0)
check.tensor(tangents, { 4 }, { 2, 8, 18, 32 }, 0)
local cubic, cubic_derivative = sm.vmap(function(value)
    return sm.jvp(function(z) return z * z * z end, { value }, { value * 2 })
end, { in_axes = 1, out_axes = 1 })(input)
check.tensor(cubic, { 4 }, { 1, 8, 27, 64 }, 0)
check.tensor(cubic_derivative, { 4 }, { 6, 48, 162, 384 }, 0)
print("PASS vmap jvp eager fallback and two-output mapping")
