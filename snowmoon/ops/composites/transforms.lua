-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

local transforms = {}

local function tensor_input(value, name)
    assert(tensor.state(value), name .. " expects a tensor")
    return value
end

local function bound(value, name)
    if type(value) == "number" then
        assert(value == value, "clamp " .. name .. " must not be NaN")
        return value
    end
    assert(tensor.state(value), "clamp " .. name .. " must be a number or tensor")
    return value
end

function transforms.clamp(input, minimum, maximum)
    tensor_input(input, "clamp")
    assert(minimum ~= nil or maximum ~= nil, "clamp requires a minimum or maximum bound")
    if minimum ~= nil then minimum = bound(minimum, "minimum") end
    if maximum ~= nil then maximum = bound(maximum, "maximum") end
    if type(minimum) == "number" and type(maximum) == "number" then
        assert(minimum <= maximum, "clamp minimum cannot exceed maximum")
    end
    local result = input
    if minimum ~= nil then
        if type(minimum) == "number" then
            result = op("where", op("le", result, minimum), minimum, result)
        else
            result = op("maximum", result, minimum)
        end
    end
    if maximum ~= nil then
        if type(maximum) == "number" then
            result = op("where", op("le", maximum, result), maximum, result)
        else
            result = op("minimum", result, maximum)
        end
    end
    return result
end

transforms.clip = transforms.clamp

function transforms.square(input)
    return op("mul", input, input)
end

function transforms.rsqrt(input)
    return op("div", 1, op("sqrt", input))
end

return transforms
