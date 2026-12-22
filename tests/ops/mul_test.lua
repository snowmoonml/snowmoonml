-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("mul", { 1, 2, 3 }, { 2 }, { 2, 4, 6 })
check.gradient(sm.mul, { sm.tensor({ 1, 2 }, { 2, 1 }), sm.tensor({ 1, 2, 3 }) })
