-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("erfc", { -1, 0, 1 }, {}, { 1.8427007929497148, 1, 0.15729920705028513 }, 1e-6)
check.gradient(sm.erfc, { sm.tensor({ -1, 0, 1 }) })
