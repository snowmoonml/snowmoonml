-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")

local adaptive = {}

function adaptive.gradient(parameter, gradient, settings)
    if settings.maximize then gradient = -gradient end
    if settings.weight_decay ~= 0 then gradient = gradient + settings.weight_decay * parameter end
    return gradient
end

function adaptive.normalize(gradient, accumulator, settings)
    if settings.eps_in_sqrt then return gradient / (accumulator + settings.eps):sqrt() end
    return gradient / (accumulator:sqrt() + settings.eps)
end

function adaptive.next_step(state)
    local step = state and state.step + 1 or 1
    assert(step < 2^53, "optimizer step exceeds exact integer range")
    return step
end

function adaptive.validate(settings)
    local eps = dtype.scalar(settings.eps)
    assert(eps > 0 and eps < math.huge, "optimizer eps must be positive and finite in float32")
    assert(dtype.scalar(settings.initial_accumulator_value) < math.huge,
        "optimizer initial_accumulator_value must be finite in float32")
    assert(dtype.scalar(settings.weight_decay) < math.huge, "optimizer weight_decay must be finite in float32")
end

return adaptive
