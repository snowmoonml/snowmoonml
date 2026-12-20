local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    for name, value in pairs({ groups = 2, bias = false }) do
        check.fails("unknown Conv1d option: " .. name, function()
            sm.nn.Conv1d(2, 2, 3, { device = device, [name] = value })
        end)
    end
    check.fails("expected Conv1d options table", function() sm.nn.Conv1d(1, 2, 3, false) end)
    check.fails("Conv1d stride", function() sm.nn.Conv1d(1, 2, 3, { stride = false }) end)
    check.fails("Conv1d padding", function() sm.nn.Conv1d(1, 2, 3, { padding = false }) end)
    check.fails("Conv1d dilation", function() sm.nn.Conv1d(1, 2, 3, { dilation = 0 }) end)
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

    local dilated = sm.nn.Conv1d(1, 1, 2, { dilation = 2, padding = 1, stride = 2, device = device })
    sm.no_grad(dilated.weight.copy_, dilated.weight, sm.tensor({ 2, 3 }, { 1, 2, 1 }, { device = device }))
    local signal = sm.tensor({ 1, 2, 3, 4, 5 }, { 1, 5, 1 }, { device = device }):requires_grad_()
    local output = dilated(signal)
    check.tensor(output:to("cpu"), { 1, 3, 1 }, { 6, 16, 8 })
    output:sum():backward()
    check.tensor(signal.grad:to("cpu"), { 1, 5, 1 }, { 0, 5, 0, 5, 0 })
    check.tensor(dilated.weight.grad:to("cpu"), { 1, 2, 1 }, { 6, 6 })
end
