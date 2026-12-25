-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local a = sm.tensor({ 1, 5, 3 })
local b = sm.tensor({ 2, 4, 3 })
check.tensor(sm.fmax(a, b), { 3 }, { 2, 5, 3 }, 0)
local updated = a * 1
assert(sm.fmax_(updated, b) == updated)
check.tensor(updated, { 3 }, { 2, 5, 3 }, 0)
check.gradient(sm.fmax, { sm.tensor({ 1, 5 }), sm.tensor({ 2, 4 }) })
