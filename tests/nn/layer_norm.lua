local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local norm = sm.nn.LayerNorm(2, 1e-5, device)
    local input = sm.tensor({ 1, 3, 2, 2 }, { 2, 2 }, { device = device })
    local expected = 1 / math.sqrt(1 + 1e-5)
    local output = norm(input)
    check.tensor(output:to("cpu"), { 2, 2 }, { -expected, expected, 0, 0 }, 1e-6)
    output:sum():backward()
    check.tensor(norm.weight.grad:to("cpu"), { 2 }, { -expected, expected }, 1e-6)
    check.tensor(norm.bias.grad:to("cpu"), { 2 }, { 2, 2 })
    check.gradient(function(x) return norm(x) end,
        { sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device }) })
    check.fails("width on the last axis", function() norm(sm.tensor({ 1 }, nil, { device = device })) end)
end
