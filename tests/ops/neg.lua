local sm = require("snowmoon")
local check = require("tests.check")

check.elementwise("neg", { 1, 0, -3 }, {}, { -1, 0, 3 })
check.gradient(sm.neg, { sm.tensor({ -1, 0, 3 }) })
