-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 4 })
local view = x:slice(2, 2, 4, 2)
check.tensor(view, { 2, 2 }, { 2, 4, 6, 8 })
view:mul_(10)
check.tensor(x, { 2, 4 }, { 1, 20, 3, 40, 5, 60, 7, 80 })
assert(x:version() == 1)
check.tensor(x:slice(2, 5), { 2, 0 }, {})
check.fails("slice step", function() x:slice(2, 1, 4, 0) end)
check.gradient(function(a) return a:slice(2, 2, 4, 2) end, { x })
check.gradient(function(a) return a:slice(2, 5) end, { x })
