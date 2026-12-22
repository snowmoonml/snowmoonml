-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local adaptive = require("snowmoon.optim.adaptive")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.01, lr_decay = 0, weight_decay = 0, initial_accumulator_value = 0,
    eps = 1e-10, eps_in_sqrt = false, maximize = false,
}
local fields = { sum = true }

local function update(parameter, gradient, state, settings)
    local step = adaptive.next_step(state)
    gradient = adaptive.gradient(parameter, gradient, settings)
    local sum = gradient * gradient + (state and state.sum or settings.initial_accumulator_value)
    local rate = settings.lr / (1 + (step - 1) * settings.lr_decay)
    return rate * adaptive.normalize(gradient, sum, settings), { step = step, sum = sum }
end

return function(parameters, options)
    local settings = optimizer.options(defaults, options)
    return optimizer.new(parameters, "Adagrad", settings, update, nil, adaptive.validate, function() return fields end)
end
