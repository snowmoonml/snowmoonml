-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local y = sm.tensor({ 1, 1, 0 })
local x = sm.tensor({ 1, -1, 2 })
check.tensor(sm.atan2(y, x), { 3 }, { math.pi / 4, 3 * math.pi / 4, 0 }, 1e-6)
local y2, x2 = sm.tensor({ 1, 1, 0 }), sm.tensor({ 1, -1, 2 })
local updated = sm.atan2_(y2, x2)
assert(updated == y2)
check.tensor(y2, { 3 }, { math.pi / 4, 3 * math.pi / 4, 0 }, 1e-6)
check.gradient(sm.atan2, { sm.tensor({ 1, 2 }), sm.tensor({ 3, -4 }) })
