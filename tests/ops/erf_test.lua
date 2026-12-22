-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("erf", { -1, 0, 1 }, {}, { -0.84270079, 0, 0.84270079 }, 1e-7)
check.gradient(sm.erf, { sm.tensor({ -1, 0, 1 }) })
