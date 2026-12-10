local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local input = sm.tensor({ -1, 0, 1 }, nil, { device = device })
    check.tensor(sm.nn.gelu(input):to("cpu"), { 3 }, { -0.158808, 0, 0.841192 }, 1e-6)
    check.gradient(sm.nn.gelu, { input })
end
