-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("asin", { -0.5, 0, 0.5 }, {}, { -math.pi / 6, 0, math.pi / 6 }, 1e-6)
check.gradient(sm.asin, { sm.tensor({ -0.5, 0, 0.5 }) })
