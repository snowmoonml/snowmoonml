local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local options = { stride = 2, padding = 1, seed = 48, device = device }
    local conv = sm.nn.Conv1d(1, 2, 3, options)
    sm.no_grad(function()
        for channel = 1, 2 do
            conv.bias:set_(channel, channel)
            for tap = 1, 3 do
                conv.weight:set_((channel == 1 and 1 or -1) * tap, channel, tap, 1)
            end
        end
    end)
    local input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 4, 1 }, { device = device })
    check.tensor(conv(input), { 2, 2, 2 }, { 9, -6, 21, -18, 29, -26, 45, -42 })
    conv(input):sum():backward()
    check.tensor(conv.weight.grad, { 2, 3, 1 }, { 8, 16, 20, 8, 16, 20 })
    check.tensor(conv.bias.grad, { 2 }, { 4, 4 })
    check.gradient(conv, { input })
end
