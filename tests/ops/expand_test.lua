-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 2, 3 }, { 2, 1 })
local view = x:expand({ 3, 2, 2 })
check.tensor(view, { 3, 2, 2 }, { 2, 2, 3, 3, 2, 2, 3, 3, 2, 2, 3, 3 })
x:set_(7, 1, 1)
assert(view:get(3, 1, 2) == 7 and view:version() == 1)
check.fails("overlapping", function() view:add_(1) end)
check.fails("overlapping", function() view:set_(9, 1, 1, 1) end)
assert(x:get(1, 1) == 7 and x:version() == 1)
check.fails("cannot broadcast", function() x:expand({ 1, 1 }) end)
check.tensor(sm.tensor({ 5 }, {}):expand({ 2, 0 }), { 2, 0 }, {})
check.gradient(function(a) return a:expand({ 3, 2, 2 }) end, { x })
local empty_gradient = sm.grad(function(a) return a:expand({ 2, 0 }):sum() end)(sm.tensor({ 2 }, {}))
check.tensor(empty_gradient, {}, { 0 })
