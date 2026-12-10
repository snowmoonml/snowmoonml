local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local attention = sm.nn.Attention(4, { heads = 2, context = 3, seed = 1729, device = device })
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local first = input({ 1, 2, 3, 4, -1, 1, 0, 0.5, 2, 2, 1, -1 }, { 1, 3, 4 })
    local second = input({ 1, 2, 3, 4, -1, 1, 0, 0.5, -9, 8, 7, 6 }, { 1, 3, 4 })
    sm.no_grad(function()
        local before = attention(first):to("cpu")
        local after = attention(second):to("cpu")
        local short = attention(first:slice(2, 1, 2)):to("cpu")
        for time = 1, 2 do
            for feature = 1, 4 do
                local value = before:get(1, time, feature)
                assert(math.abs(value - after:get(1, time, feature)) < 1e-6, "attention read a future token")
                assert(math.abs(value - short:get(1, time, feature)) < 1e-6, "attention prefix changed with length")
            end
        end
        assert(math.abs(before:get(1, 3, 1) - after:get(1, 3, 1)) > 0.01)
    end)
    check.gradient(function(x) return attention(x) end,
        { input({ 0.5, -0.3, 0.2, 0.1, -0.2, 0.7, 0.3, 0.4 }, { 1, 2, 4 }) })
end
