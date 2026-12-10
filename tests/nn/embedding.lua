local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local layer = sm.nn.Embedding(3, 2, 1729, device)
    local function tokens(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    sm.no_grad(function()
        for row = 1, 3 do
            layer.weight:set_(row, row, 1):set_(10 * row, row, 2)
        end
    end)
    local result = layer(tokens({ 2, 1, 2, 3 }, { 2, 2 }):transpose(1, 2))
    check.tensor(result:to("cpu"), { 2, 2, 2 }, { 2, 20, 2, 20, 1, 10, 3, 30 })
    result:sum():backward()
    check.tensor(layer.weight.grad:to("cpu"), { 3, 2 }, { 1, 1, 2, 2, 1, 1 })
    check.tensor(layer(tokens({}, { 0 })), { 0, 2 }, {})
    check.fails("class out of range", function() layer(tokens({ 0 })) end)
    check.fails("class out of range", function() layer(tokens({ 1.5 })) end)
end
