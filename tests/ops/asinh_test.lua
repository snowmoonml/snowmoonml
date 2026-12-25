-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local one = math.log(1 + math.sqrt(2))
check.elementwise("asinh", { -1, 0, 1 }, {}, { -one, 0, one }, 1e-6)
check.gradient(sm.asinh, { sm.tensor({ -1, 0, 1, 2 }) })
