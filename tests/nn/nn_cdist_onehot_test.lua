-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local ids = sm.indices({ 1, 3, 2 }, { 3 })
local one = sm.nn.one_hot(ids, 3)
check.tensor(one, { 3, 3 }, { 1, 0, 0, 0, 0, 1, 0, 1, 0 }, 0)
check.tensor(sm.nn.functional.one_hot(ids, 3), { 3, 3 }, { 1, 0, 0, 0, 0, 1, 0, 1, 0 }, 0)
assert(sm.nn.one_hot == sm.one_hot)

local x1 = sm.tensor({ 0, 0, 1, 0 }, { 1, 2, 2 })
local x2 = sm.tensor({ 0, 0, 0, 1 }, { 1, 2, 2 })
check.tensor(sm.nn.cdist(x1, x2), { 1, 2, 2 }, { 0, 1, 1, math.sqrt(2) }, 1e-6)
check.tensor(sm.nn.functional.cdist(x1, x2), { 1, 2, 2 }, { 0, 1, 1, math.sqrt(2) }, 1e-6)
assert(sm.nn.cdist == sm.cdist)
print("PASS sm.nn.functional one_hot/cdist and sm.nn aliases")
