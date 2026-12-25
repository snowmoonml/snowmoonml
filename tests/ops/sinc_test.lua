-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("sinc", { -0.5, 0, 1 }, {}, { 2 / math.pi, 1, 0 }, 1e-6)
check.gradient(sm.sinc, { sm.tensor({ -0.5, 0.5, 1.5 }) })
