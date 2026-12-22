-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("minimum", { -4, 0, 3 }, { 0 }, { -4, 0, 0 })
check.gradient(sm.minimum, { sm.tensor({ 1, 3, -2 }), sm.tensor({ 2, 1, 1 }) })
