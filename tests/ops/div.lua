local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("div", { 6, 0, -3 }, { 3 }, { 2, 0, -1 })
check.gradient(sm.div, { sm.tensor({ -1, 2, 3 }), sm.tensor({ 2, 3, 4 }) })
