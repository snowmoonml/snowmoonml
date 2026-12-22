-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("abs", { -3, 0, 4 }, {}, { 3, 0, 4 })
check.gradient(sm.abs, { sm.tensor({ -2, 0.5, 3 }) })
