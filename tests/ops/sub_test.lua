local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("sub", { 1, 2, 3 }, { 2 }, { -1, 0, 1 })
check.gradient(sm.sub, { sm.tensor({ 1, 2, 3 }), sm.tensor({ 2 }, {}) })
