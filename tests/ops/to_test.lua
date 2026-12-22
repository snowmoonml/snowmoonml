-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local matrix = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local view = matrix:transpose(1, 2)
local copy = view:to("cpu")
assert(copy:device() == "cpu")
check.tensor(copy, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
copy:set_(10, 1, 1)
assert(matrix:get(1, 1) == 1 and matrix:version() == 0)
check.gradient(function(x) return x:transpose(1, 2):to(x:device()) end, { matrix })
check.fails("expected device", function() view:to("other") end)
