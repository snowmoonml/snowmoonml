-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local optimizer = require("snowmoon.optim.optimizer")

local function update(parameter, gradient, state, settings)
    local beta1, beta2 = settings.beta1, settings.beta2
    local step = state and state.step + 1 or 1
    if settings.maximize then gradient = -gradient end
    if settings.weight_decay ~= 0 then gradient = gradient + settings.weight_decay * parameter end
    local first = (1 - beta1) * gradient
    local inf = gradient:abs() + settings.eps
    if state then
        first = beta1 * state.first + first
        inf = (beta2 * state.inf):maximum(inf)
    end
    local correction = 1 - beta1 ^ step
    return settings.lr * first / (correction * inf), { step = step, first = first, inf = inf }
end

local function validate(settings)
    assert(settings.beta1 < 1 and settings.beta2 < 1, "Adamax betas must be below 1")
    assert(settings.eps > 0, "Adamax eps must be positive")
end

local function state_fields()
    return { first = true, inf = true }
end

return function(parameters, options)
    local settings = optimizer.options({ lr = 0.002, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
        weight_decay = 0, maximize = false }, options)
    return optimizer.new(parameters, "Adamax", settings, update, nil, validate, state_fields)
end
