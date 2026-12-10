local optimizer = require("snowmoon.optim.optimizer")

local function update(parameter, gradient, state, settings)
    local beta1, beta2 = settings.beta1, settings.beta2
    local step = state and state.step + 1 or 1
    local first = (1 - beta1) * gradient
    local second = (1 - beta2) * (gradient * gradient)
    if state then
        first = beta1 * state.first + first
        second = beta2 * state.second + second
    end
    local corrected_first = first / (1 - beta1 ^ step)
    local corrected_second = second / (1 - beta2 ^ step)
    local direction = corrected_first / (corrected_second:sqrt() + settings.eps)
    local delta = settings.lr * direction + (settings.lr * settings.weight_decay) * parameter
    return delta, { step = step, first = first, second = second }
end

return function(parameters, options)
    local settings = optimizer.options({ lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
        weight_decay = 0.01 }, options)
    assert(settings.beta1 < 1 and settings.beta2 < 1, "AdamW betas must be below 1")
    assert(settings.eps > 0, "AdamW eps must be positive")
    return optimizer.new(parameters, "AdamW", settings, update)
end
