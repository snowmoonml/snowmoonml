-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local bfloat16 = dtype.resolve("bfloat16")
local scratch = ffi.typeof("float[1]")()
local SELU_ALPHA = dtype.scalar(1.6732632423543772)
local SELU_SCALE = dtype.scalar(1.0507009873554805)
local cpu = {}

local function round(value)
    scratch[0] = value
    return scratch[0]
end

local function elu_curve(x, alpha)
    local exponential = round(math.exp(x))
    local difference = round(exponential - 1)
    return round(alpha * difference), exponential
end

local function forward_value(kind, x, alpha)
    if kind == 1 then
        return x <= 0 and 0 or x
    elseif kind == 2 then
        return x < 0 and round(x * alpha) or x
    elseif kind == 3 or kind == 4 then
        local value
        if x < 0 then
            value = elu_curve(x, alpha)
            if kind == 4 then value = round(SELU_SCALE * value) end
        else
            value = kind == 3 and x or round(SELU_SCALE * x)
        end
        return value
    elseif kind == 5 then
        local tail = math.exp(-math.abs(x))
        return round(x >= 0 and 1 / (1 + tail) or tail / (1 + tail))
    elseif kind == 6 then
        return round(math.tanh(x))
    end
    return x
end

local function backward_value(kind, x, gradient, alpha)
    if kind == 1 then
        return x <= 0 and 0 or gradient
    elseif kind == 2 then
        return x < 0 and round(gradient * alpha) or gradient
    elseif kind == 3 or kind == 4 then
        local base = kind == 3 and gradient or round(gradient * SELU_SCALE)
        if x < 0 then
            local _, exponential = elu_curve(x, alpha)
            local scaled = round(base * alpha)
            return round(scaled * exponential)
        end
        return base
    elseif kind == 5 then
        local tail = math.exp(-math.abs(x))
        local denominator = 1 + tail
        return round(gradient * (tail / (denominator * denominator)))
    elseif kind == 6 then
        local output = round(math.tanh(x))
        local square = round(output * output)
        local factor = round(1 - square)
        return round(gradient * factor)
    end
    return gradient
end

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    local source = ffi.cast("uint16_t *", input.buffer.data)
    local destination = ffi.cast("uint16_t *", output.buffer.data)
    local source_offset, destination_offset = input.offset, output.offset
    local alpha = dtype.scalar(plan.alpha)
    for index = 0, output.count - 1 do
        local x = bfloat16.decode(source[source_offset + index])
        destination[destination_offset + index] = bfloat16.encode(forward_value(plan.kind, x, alpha))
    end
end

function cpu.backward(output, plan, input, gradient)
    local source = ffi.cast("uint16_t *", input.buffer.data)
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset, gradient_offset = input.offset, gradient.offset
    local destination_offset = output.offset
    local alpha = dtype.scalar(plan.alpha)
    for index = 0, output.count - 1 do
        local x = bfloat16.decode(source[source_offset + index])
        local g = grad[gradient_offset + index]
        destination[destination_offset + index] = backward_value(plan.kind, x, g, alpha)
    end
end

return cpu
