-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("exp2", { -1, 0, 2 }, {}, { 0.5, 1, 4 }, 1e-6)
check.gradient(sm.exp2, { sm.tensor({ -1, 0, 2 }) })
