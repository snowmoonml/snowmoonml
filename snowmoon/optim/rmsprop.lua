-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local adaptive = require("snowmoon.optim.adaptive")
local dtype = require("snowmoon.core.dtype")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.01, alpha = 0.99, eps = 1e-8, weight_decay = 0, initial_accumulator_value = 0,
    momentum = 0, centered = false, eps_in_sqrt = false, maximize = false,
}

local function update(parameter, gradient, state, settings)
    local next_state = { step = adaptive.next_step(state) }
    gradient = adaptive.gradient(parameter, gradient, settings)
    local alpha, complement = settings.alpha, 1 - settings.alpha
    local square_avg = complement * (gradient * gradient) + alpha * (state and state.square_avg
        or settings.initial_accumulator_value)
    next_state.square_avg = square_avg
    local variance = square_avg
    if settings.centered then
        local grad_avg = complement * gradient
        if state then grad_avg = alpha * state.grad_avg + grad_avg end
        next_state.grad_avg = grad_avg
        -- Roundoff can make E[g²] - E[g]² negative.
        variance = (square_avg - grad_avg * grad_avg):maximum(0)
    end
    local direction = adaptive.normalize(gradient, variance, settings)
    if settings.momentum > 0 then
        if state then direction = settings.momentum * state.momentum_buffer + direction end
        next_state.momentum_buffer = direction
    end
    return settings.lr * direction, next_state
end

local function validate(settings)
    adaptive.validate(settings)
    assert(settings.alpha <= 1, "RMSprop alpha must be in [0, 1]")
    assert(dtype.scalar(settings.momentum) < math.huge, "RMSprop momentum must be finite in float32")
end

local function state_fields(settings)
    return { square_avg = true, grad_avg = settings.centered or nil, momentum_buffer = settings.momentum > 0 or nil }
end

return function(parameters, options)
    local settings = optimizer.options(defaults, options)
    return optimizer.new(parameters, "RMSprop", settings, update, nil, validate, state_fields)
end
