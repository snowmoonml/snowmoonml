-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("sqrt", { 0, 1, 9 }, {}, { 0, 1, 3 })
check.gradient(sm.sqrt, { sm.tensor({ 0.25, 1, 9 }) })
