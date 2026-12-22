-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
check.tensor(sm.select(x, 2, 2), { 2 }, { 2, 5 })
check.tensor(x:select(1, 2):select(1, 1), {}, { 4 })
check.fails("index out of range", function() x:select(1, 0) end)
check.gradient(function(a) return a:select(2, 2) end, { x })
