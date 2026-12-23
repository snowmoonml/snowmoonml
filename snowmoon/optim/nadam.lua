-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local optimizer = require("snowmoon.optim.optimizer")

local function update(parameter, gradient, state, settings)
    local beta1, beta2 = settings.beta1, settings.beta2
    local step = state and state.step + 1 or 1
    if settings.maximize then gradient = -gradient end
    local decay_delta
    if settings.weight_decay ~= 0 then
        if settings.decoupled_weight_decay then
            decay_delta = (settings.lr * settings.weight_decay) * parameter
        else
            gradient = gradient + settings.weight_decay * parameter
        end
    end

    local decay = settings.momentum_decay
    local mu = beta1 * (1 - 0.5 * (0.96 ^ (step * decay)))
    local mu_next = beta1 * (1 - 0.5 * (0.96 ^ ((step + 1) * decay)))
    local previous = state and state.mu_product or 1
    local mu_product = previous * mu
    local mu_product_next = mu_product * mu_next

    local first = (1 - beta1) * gradient
    local second = (1 - beta2) * (gradient * gradient)
    if state then
        first = beta1 * state.first + first
        second = beta2 * state.second + second
    end
    local denominator = (second / (1 - beta2 ^ step)):sqrt() + settings.eps
    local direction = settings.lr * ((1 - mu) * gradient / (1 - mu_product)
        + mu_next * first / (1 - mu_product_next)) / denominator
    if decay_delta then direction = direction + decay_delta end
    return direction, { step = step, first = first, second = second, mu_product = mu_product }
end

local function validate(settings)
    assert(settings.beta1 < 1 and settings.beta2 < 1, "NAdam betas must be below 1")
    assert(settings.eps > 0, "NAdam eps must be positive")
end

local function state_fields()
    return { first = true, second = true, mu_product = "scalar" }
end

return function(parameters, options)
    local settings = optimizer.options({ lr = 0.002, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
        weight_decay = 0, momentum_decay = 0.004, decoupled_weight_decay = false,
        maximize = false }, options)
    return optimizer.new(parameters, "NAdam", settings, update, nil, validate, state_fields)
end
