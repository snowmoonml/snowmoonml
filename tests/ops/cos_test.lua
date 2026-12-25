-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("cos", { -1, 0, 1 }, {}, { math.cos(1), 1, math.cos(1) }, 1e-6)
check.gradient(sm.cos, { sm.tensor({ -1, 0, 1 }) })
