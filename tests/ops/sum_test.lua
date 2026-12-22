-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2)
check.tensor(x:sum(), {}, { 21 })
check.tensor(x:sum(2), { 3 }, { 5, 7, 9 })
check.tensor(x:sum(1, true), { 1, 2 }, { 6, 15 })
check.tensor(x:sum(nil, true), { 1, 1 }, { 21 })
check.tensor(sm.tensor({}, { 2, 0 }):sum(2), { 2 }, { 0, 0 })
check.tensor(sm.tensor({}, { 2, 0 }):sum(1), { 0 }, {})
check.tensor(sm.tensor({ 4 }, {}):sum(), {}, { 4 })
check.fails("dimension out of range", function() x:sum(3) end)
check.gradient(function(a) return a:sum(2) end, { x })
check.gradient(function(a) return a:sum(1, true) end, { x })
check.gradient(sm.sum, { x })
