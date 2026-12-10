local sm = require("snowmoon")
local check = require("tests.check")

local mask = sm.tensor({ 0, -1 }, { 2, 1 })
local values = sm.tensor({ 3, 4, 5 })
check.tensor(sm.where(mask, values, 9), { 2, 3 }, { 9, 9, 9, 3, 4, 5 })
check.gradient(function(left, right) return sm.where(mask, left, right) end, { values, sm.tensor({ 9 }, {}) })
local mask_only = sm.grad(function(x) return sm.where(x, 1, 2):sum() end)(mask)
check.tensor(mask_only, { 2, 1 }, { 0, 0 })
