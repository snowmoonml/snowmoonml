-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.tensor(sm.le(0, sm.tensor({ -1, 0, 1 })), { 3 }, { 0, 1, 1 })
local x = sm.tensor({ -1, 1 }):requires_grad_()
assert(not sm.le(0, x):requires_grad())
