-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.tensor(sm.lt(sm.tensor({ -1, 0, 1 }), 0), { 3 }, { 1, 0, 0 })
local x = sm.tensor({ -1, 1 }):requires_grad_()
assert(not sm.lt(x, 0):requires_grad())
