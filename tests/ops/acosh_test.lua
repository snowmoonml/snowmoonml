-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function expected(value) return math.log(value + math.sqrt(value * value - 1)) end
check.elementwise("acosh", { 1.5, 2, 3 }, {}, { expected(1.5), expected(2), expected(3) }, 1e-6)
check.gradient(sm.acosh, { sm.tensor({ 1.5, 2, 3 }) })
