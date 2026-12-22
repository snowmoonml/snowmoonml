-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("maximum", { -4, 0, 3 }, { 0 }, { 0, 0, 3 })
check.gradient(sm.maximum, { sm.tensor({ 1, 3, -2 }), sm.tensor({ 2, 1, 1 }) })
