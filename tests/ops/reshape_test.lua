-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local flat = sm.reshape(x, { 4 })
check.tensor(flat, { 4 }, { 1, 2, 3, 4 })
local tail = x:select(1, 2):reshape({ 1, 2 })
tail:set_(12, 1, 1)
assert(flat:get(3) == 12 and x:version() == 1 and tail:version() == 1)
check.tensor(sm.tensor({}, { 2, 0 }):reshape({ 0, 3 }), { 0, 3 }, {})
check.fails("element count", function() x:reshape({ 5 }) end)
check.fails("contiguous", function() x:transpose(1, 2):reshape({ 4 }) end)
check.gradient(function(a) return a:reshape({ 4 }) end, { x })
