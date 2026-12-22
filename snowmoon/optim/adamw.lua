-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.adamw")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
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

local function try_fused(active, states)
    local written = {}
    for _, entry in ipairs(active) do
        local target = tensor.state(entry.parameter)
        if target.buffer.device ~= "cuda" or target.count == 0 or written[target.buffer]
            or not layout.is_contiguous(target) then return false end
        written[target.buffer] = true
    end
    for _, entry in ipairs(active) do
        local source = tensor.state(entry.gradient)
        -- The staged update reads all gradients before writing any parameter.
        if source.buffer.device ~= "cuda" or source.buffer.dtype ~= "float32" or written[source.buffer]
            or not layout.is_contiguous(source) then return false end
    end

    -- Prepare every update before mutating parameters or optimizer state.
    for _, entry in ipairs(active) do
        local target = tensor.state(entry.parameter)
        local previous = states[entry.parameter]
        local first = previous and previous.first or tensor.empty(target.shape, "cuda", "float32")
        local second = previous and previous.second or tensor.empty(target.shape, "cuda", "float32")
        local step = previous and previous.step + 1 or 1
        entry.args = cuda.prepare(target, tensor.state(entry.gradient), tensor.state(first), tensor.state(second),
            step, entry.settings, not previous)
        entry.state = { first = first, second = second, step = step }
    end
    for _, entry in ipairs(active) do
        cuda.run(entry.args, entry)
        tensor.bump(tensor.state(entry.parameter))
        states[entry.parameter] = entry.state
    end
    return true
end

local function validate(settings)
    assert(settings.beta1 < 1 and settings.beta2 < 1, "AdamW betas must be below 1")
    assert(settings.eps > 0, "AdamW eps must be positive")
end

local moments = { first = true, second = true }
local function state_fields()
    return moments
end

return function(parameters, options)
    local settings = optimizer.options({ lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
        weight_decay = 0.01 }, options)
    return optimizer.new(parameters, "AdamW", settings, update, try_fused, validate, state_fields)
end
