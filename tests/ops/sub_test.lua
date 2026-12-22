-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("sub", { 1, 2, 3 }, { 2 }, { -1, 0, 1 })
check.gradient(sm.sub, { sm.tensor({ 1, 2, 3 }), sm.tensor({ 2 }, {}) })

local matrix = sm.tensor({ 0, 0, 1, 2, 3, 4 }, { 3, 2 }):slice(1, 2, 3)
local bias = sm.tensor({ 0, 10, 20 }):slice(1, 2, 3)
check.tensor(matrix - bias, { 2, 2 }, { -9, -18, -7, -16 })
check.tensor(bias - matrix, { 2, 2 }, { 9, 18, 7, 16 })
check.tensor(matrix - bias:reshape({ 2, 1 }), { 2, 2 }, { -9, -8, -17, -16 })
check.gradient(sm.sub, { matrix, bias })
