-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("acos", { -0.5, 0, 0.5 }, {}, { 2 * math.pi / 3, math.pi / 2, math.pi / 3 }, 1e-6)
check.gradient(sm.acos, { sm.tensor({ -0.5, 0, 0.5 }) })
