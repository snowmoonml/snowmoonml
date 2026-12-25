-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ -4, -2, 0, 2, 4 }, { 5 })
local eval = sm.nn.RReLU({ lower = 0.1, upper = 0.3 }):eval()
check.tensor(eval(input), { 5 }, { -0.8, -0.4, 0, 2, 4 }, 1e-6)
local eval_functional = sm.nn.functional.rrelu(input, { lower = 0.1, upper = 0.3, training = false })
check.tensor(eval_functional, { 5 }, { -0.8, -0.4, 0, 2, 4 }, 1e-6)
local trained = sm.nn.RReLU({ lower = 0.1, upper = 0.3, seed = 17 }):train()
local out1 = trained(input)
local out2 = sm.nn.RReLU({ lower = 0.1, upper = 0.3, seed = 17 }):train()(input)
check.tensor(out1, { 5 }, out2:to_table({ flat = true }), 0)
for index = 1, 5 do
    local value = input:get(index)
    if value >= 0 then assert(math.abs(out1:get(index) - value) < 1e-6)
    else
        local slope = out1:get(index) / value
        assert(slope >= 0.1 - 1e-6 and slope <= 0.3 + 1e-6, "RReLU slope outside bounds")
    end
end
local functional_trained = sm.nn.functional.rrelu(input, { lower = 0.1, upper = 0.3, training = true, seed = 9 })
assert(functional_trained:shape()[1] == 5)
local top = sm.rrelu(input, { lower = 0.2, upper = 0.4, training = true, seed = 5 })
assert(top:shape()[1] == 5)
local method = input:rrelu({ lower = 0.2, upper = 0.4, training = true, seed = 5 })
check.tensor(method, { 5 }, top:to_table({ flat = true }), 0)
local bf = sm.nn.RReLU({ seed = 3 }):train()(sm.cast(input, "bfloat16"))
assert(bf:dtype() == "bfloat16")
local grad = sm.grad(function(x)
    local layer = sm.nn.RReLU({ lower = 0.1, upper = 0.3, seed = 11 })
    layer:train()
    return layer(x):sum()
end)(input)
assert(grad:shape()[1] == 5)
check.fails("unknown RReLU option", function() sm.nn.RReLU({ bogus = 1 }) end)
check.fails("lower and upper must satisfy", function() sm.nn.RReLU({ lower = 0.5, upper = 0.2 }) end)
print("PASS RReLU module/functional/top-level/method, deterministic training, eval averages, BF16, gradients")
