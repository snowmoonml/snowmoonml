-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("div", { 6, 0, -3 }, { 3 }, { 2, 0, -1 })
local view = sm.tensor({ 99, 2, 4, 8 }):slice(1, 2, 4)
check.tensor(16 / view, { 3 }, { 8, 4, 2 })
check.tensor(view / sm.tensor({ 1, 2, 4 }, { 1, 3 }), { 1, 3 }, { 2, 2, 2 })
check.gradient(sm.div, { sm.tensor({ -1, 2, 3 }), sm.tensor({ 2, 3, 4 }) })
