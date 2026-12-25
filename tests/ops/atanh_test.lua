-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("atanh", { -0.5, 0, 0.5 }, {}, { 0.5 * math.log(1 / 3), 0, 0.5 * math.log(3) }, 1e-6)
check.gradient(sm.atanh, { sm.tensor({ -0.5, 0, 0.5 }) })
