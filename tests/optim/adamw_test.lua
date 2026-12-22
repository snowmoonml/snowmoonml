-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local weight = sm.tensor({ 2 }, {}):requires_grad_()
local lr, beta1, beta2, eps, decay = 0.1, 0.7, 0.9, 1e-6, 0.2
local optimizer = sm.optim.AdamW({ weight }, { lr = lr, beta1 = beta1, beta2 = beta2, eps = eps,
    weight_decay = decay })
local expected, m, v = 2, 0, 0
for step, value in ipairs({ 3, -2, 0 }) do
    weight.grad = sm.tensor({ value }, {})
    optimizer:step()
    m = beta1 * m + (1 - beta1) * value
    v = beta2 * v + (1 - beta2) * value * value
    expected = expected * (1 - lr * decay)
        - lr * (m / (1 - beta1 ^ step)) / (math.sqrt(v / (1 - beta2 ^ step)) + eps)
    check.tensor(weight, {}, { expected }, 2e-6)
    assert(weight:version() == step)
    optimizer:zero_grad()
    optimizer:step()
    assert(weight:version() == step)
end

local decay_only = sm.tensor({ 2 }):requires_grad_()
decay_only.grad = sm.tensor({ 0 })
sm.optim.AdamW({ decay_only }, { lr = lr, weight_decay = decay }):step()
check.tensor(decay_only, { 1 }, { 2 * (1 - lr * decay) }, 2e-6)
check.fails("betas must be below 1", function() sm.optim.AdamW({ weight }, { beta2 = 1 }) end)
check.fails("eps must be positive", function() sm.optim.AdamW({ weight }, { eps = 0 }) end)
