-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("atan", { -1, 0, 1 }, {}, { -math.pi / 4, 0, math.pi / 4 }, 1e-6)
check.gradient(sm.atan, { sm.tensor({ -1, 0, 1 }) })
