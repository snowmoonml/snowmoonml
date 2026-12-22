-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
check.tensor(sm.transpose(x, 1, 2), { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
check.tensor(x:transpose(2, 2), { 2, 3 }, { 1, 2, 3, 4, 5, 6 })
check.gradient(function(a) return a:transpose(1, 2) end, { x })
