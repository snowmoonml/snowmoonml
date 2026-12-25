-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("cbrt", { -8, 0, 27 }, {}, { -2, 0, 3 }, 1e-6)
check.gradient(sm.cbrt, { sm.tensor({ -8, 27 }) })
