-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local optimizer = require("snowmoon.optim.optimizer")

local function update(parameter, gradient, state, settings)
    local step = state and state.step + 1 or 1
    if settings.maximize then gradient = -gradient end
    if settings.weight_decay ~= 0 then gradient = gradient + settings.weight_decay * parameter end
    local rho = settings.rho
    local square_avg = (1 - rho) * (gradient * gradient)
    local accumulated = state and state.acc_delta or nil
    if state then
        square_avg = rho * state.square_avg + square_avg
        accumulated = state.acc_delta
    end
    local old_accumulated = accumulated or (gradient * 0)
    local delta = ((old_accumulated + settings.eps):sqrt()
        / (square_avg + settings.eps):sqrt()) * gradient
    local acc_delta = rho * old_accumulated + (1 - rho) * (delta * delta)
    return settings.lr * delta, { step = step, square_avg = square_avg, acc_delta = acc_delta }
end

local function validate(settings)
    assert(settings.rho <= 1, "Adadelta rho must be in [0, 1]")
    assert(settings.eps > 0, "Adadelta eps must be positive")
end

local function state_fields()
    return { square_avg = true, acc_delta = true }
end

return function(parameters, options)
    local settings = optimizer.options({ lr = 1.0, rho = 0.9, eps = 1e-6, weight_decay = 0,
        maximize = false }, options)
    return optimizer.new(parameters, "Adadelta", settings, update, nil, validate, state_fields)
end
