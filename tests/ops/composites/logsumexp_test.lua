-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local zeros = sm.zeros({ 2, 3, 4 }, { device = device })
    check.tensor(zeros:logsumexp(), {}, { math.log(24) }, 1e-6)
    check.tensor(zeros:transpose(1, 3):logsumexp({ 3, 2 }, true), { 4, 1, 1 },
        { math.log(6), math.log(6), math.log(6), math.log(6) }, 1e-6)
    check.tensor(zeros:logsumexp({ 1, 3 }), { 3 }, { math.log(8), math.log(8), math.log(8) }, 1e-6)
    assert(zeros:logsumexp({}) == zeros)
    check.fails("duplicate reduction dimension", function() return zeros:logsumexp({ 2, 2 }) end)
    check.tensor(sm.zeros({ 2, 0 }, { device = device }):logsumexp(2), { 2 }, { -math.huge, -math.huge })

    local shifted = tensor({ 0, -20, -math.huge, -math.huge, math.huge, 0 }, { 3, 2 })
    local result = shifted:logsumexp(2)
    assert(math.abs(result:get(1) - math.exp(-20)) < 1e-15)
    assert(result:get(2) == -math.huge and result:get(3) == math.huge)
    assert(tensor({ 0, 0 / 0 }):logsumexp():isnan():get())
    local large = tensor({ 1e20, 1e20 }):requires_grad_()
    large:logsumexp():backward()
    check.tensor(large.grad, { 2 }, { 0.5, 0.5 })

    local input = tensor({ -2, 1, 0, 3 }, { 2, 2 }):transpose(1, 2)
    check.gradient(function(x) return x:logsumexp(2) end, { input })
    local compiled = sm.jit(function(x) return x:logsumexp(2, true) end)
    check.tensor(compiled(input), { 2, 1 }, { math.log(1 + math.exp(-2)), 3 + math.log(1 + math.exp(-2)) }, 1e-6)
    assert(input:cast("bfloat16"):logsumexp():dtype() == "float32")
    print("PASS " .. device .. " logsumexp including strided axes, tiny tails, and gradients")
end
