-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 })
check.tensor(input:unfold1d(3, 2, 1), { 1, 2, 3, 2 }, { 0, 0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8 })
check.tensor(input:transpose(2, 3):unfold1d(2), { 1, 1, 2, 4 }, { 1, 3, 5, 7, 2, 4, 6, 8 })
check.tensor(input:unfold1d(5), { 1, 0, 5, 2 }, {})

local tracking = input:requires_grad_()
local windows = tracking:unfold1d(3, 1, 1)
windows:sum():backward()
check.tensor(tracking.grad, { 1, 4, 2 }, { 2, 2, 3, 3, 3, 3, 2, 2 })
sm.no_grad(function() windows:set_(0, 1, 2, 1, 1) end)
assert(input:get(1, 1, 1) == 1)

check.gradient(function(x) return x:unfold1d(3, 2, 2) end, { input:requires_grad_(false) })
check.fails("window padding", function() input:unfold1d(2, 1, -1) end)
