local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local values = {}
    for i = 1, 512 do values[i] = 1 end
    local input = sm.tensor(values, { 16, 32 }, { device = device }):transpose(1, 2):requires_grad_()
    local result = sm.nn.dropout(input, 0.25, 41009)
    local cpu = sm.nn.dropout(sm.tensor(values, { 32, 16 }, { device = "cpu" }), 0.25, 41009)
    local actual = result:to("cpu")
    assert((actual - cpu):abs():max():get() == 0)
    local sum = actual:sum():get()
    assert(sum > 0.85 * #values and sum < 1.15 * #values, "dropout mask density is outside the expected range")
    result:sum():backward()
    assert((input.grad:to("cpu") - actual):abs():max():get() == 0)
    check.gradient(function(x) return sm.nn.dropout(x:erf(), 0.25, 1337) end,
        { sm.tensor({ -1, -0.25, 0.5, 2 }, { 2, 2 }, { device = device }) })
    check.fails("probability", function() sm.nn.dropout(input, 1, 41009) end)
    print("PASS " .. device .. " seeded dropout, strided views, backward mask replay, and erf gradients")
end
