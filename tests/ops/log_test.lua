-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("log", { 1, 2, 4 }, {}, { 0, math.log(2), math.log(4) }, 1e-6)
check.gradient(sm.log, { sm.tensor({ 0.5, 1, 2 }) })
