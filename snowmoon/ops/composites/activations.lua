-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local activations = {}

local function input_tensor(value, name)
    assert(tensor.state(value), name .. " expects a tensor")
    return value
end

local function finite(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        name .. " must be a finite number")
    return value
end

function activations.relu(input)
    input_tensor(input, "relu")
    return op("where", op("le", input, 0), 0, input)
end

function activations.leaky_relu(input, negative_slope)
    input_tensor(input, "leaky_relu")
    local slope = negative_slope == nil and 0.01 or finite(negative_slope, "leaky_relu negative_slope")
    return op("where", op("lt", input, 0), op("mul", input, slope), input)
end

function activations.elu(input, alpha)
    input_tensor(input, "elu")
    alpha = alpha == nil and 1 or finite(alpha, "elu alpha")
    local negative = op("lt", input, 0)
    -- Clamp the exponential input branch so unused positive values cannot overflow.
    local safe = op("where", negative, input, 0)
    local curve = op("mul", alpha, op("sub", op("exp", safe), 1))
    return op("where", negative, curve, input)
end

function activations.selu(input)
    input_tensor(input, "selu")
    local alpha = 1.6732632423543772
    local scale = 1.0507009873554805
    return op("mul", scale, activations.elu(input, alpha))
end

function activations.sigmoid(input)
    input_tensor(input, "sigmoid")
    return op("sigmoid", input)
end

function activations.tanh(input)
    input_tensor(input, "tanh")
    return op("tanh", input)
end

return activations
