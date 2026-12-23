-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local weight = sm.tensor({ 2 }, {}):requires_grad_()
local lr, beta1, beta2, eps, decay = 0.1, 0.7, 0.9, 1e-6, 0.2
local optimizer = sm.optim.Adam({ weight }, { lr = lr, beta1 = beta1, beta2 = beta2, eps = eps,
    weight_decay = decay })
local expected, m, v = 2, 0, 0
for step, value in ipairs({ 3, -2, 0 }) do
    weight.grad = sm.tensor({ value }, {})
    optimizer:step()
    local gradient = value + decay * expected
    m = beta1 * m + (1 - beta1) * gradient
    v = beta2 * v + (1 - beta2) * gradient * gradient
    expected = expected - lr * (m / (1 - beta1 ^ step)) / (math.sqrt(v / (1 - beta2 ^ step)) + eps)
    check.tensor(weight, {}, { expected }, 2e-6)
    assert(weight:version() == step)
    optimizer:zero_grad()
    optimizer:step()
    assert(weight:version() == step)
end

local state = optimizer:state_dict()
assert(state.kind == "Adam")
local copy = sm.tensor({ weight:get() }, {}):requires_grad_()
local restored = sm.optim.Adam({ copy }, { lr = lr, beta1 = beta1, beta2 = beta2, eps = eps,
    weight_decay = decay })
restored:load_state_dict(state)
copy.grad = sm.tensor({ 1 }, {})
weight.grad = sm.tensor({ 1 }, {})
restored:step()
optimizer:step()
assert(math.abs(copy:get() - weight:get()) < 1e-7)

local rate_parameter = sm.tensor({ 1 }):requires_grad_()
local rate_optimizer = sm.optim.Adam({ rate_parameter }, { lr = 0.5, weight_decay = 0 })
rate_parameter.grad = sm.tensor({ 1 })
rate_optimizer:step(0.1)
assert(rate_parameter:item() < 1)

local first = sm.tensor({ 1 }, nil, { device = "cpu" }):requires_grad_()
local second = sm.tensor({ 2 }, nil, { device = "cpu" }):requires_grad_()
local grouped = sm.optim.Adam({
    { params = { first }, lr = 0.1 },
    { params = { second } },
}, { lr = 0.01 })
first.grad, second.grad = sm.tensor({ 1 }), sm.tensor({ 1 })
grouped:step()
check.fails("betas must be below 1", function() sm.optim.Adam({ weight }, { beta1 = 1 }) end)
check.fails("eps must be positive", function() sm.optim.Adam({ weight }, { eps = 0 }) end)
print("PASS Adam coupled weight decay, state restore, rate override, and groups")
