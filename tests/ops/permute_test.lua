-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 2, 3 })
local view = x:permute({ 3, 1, 2 })
check.tensor(view, { 3, 1, 2 }, { 1, 4, 2, 5, 3, 6 })
view:set_(9, 2, 1, 2)
assert(x:get(1, 2, 2) == 9 and view:version() == 1)
check.fails("unique", function() x:permute({ 1, 1, 2 }) end)
check.fails("one axis per dimension", function() x:permute({ 1, 2 }) end)
check.gradient(function(a) return a:permute({ 3, 1, 2 }) end, { x })
