-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local bfloat16 = dtype.resolve("bfloat16")
local float_scratch = ffi.typeof("float[1]")()
local silu = {}

local function forward_value(input)
    if input >= 0 then return input / (1 + math.exp(-input)) end
    local half = math.exp(input / 2)
    return (input * half) * half / (1 + half * half)
end

local function backward_value(gradient, input)
    if input >= 0 then
        local exponential = math.exp(-input)
        local denominator = 1 + exponential
        return gradient * ((1 + input * exponential / denominator) / denominator)
    end
    local half = math.exp(input / 2)
    local denominator = 1 + half * half
    return gradient * (((1 + input / denominator) * half) * half / denominator)
end

function silu.forward(output, plan, inputs)
    local input = inputs[1]
    local source = ffi.cast("uint16_t *", input.buffer.data)
    local destination = ffi.cast("uint16_t *", output.buffer.data)
    local source_offset, destination_offset = input.offset, output.offset
    for index = 0, output.count - 1 do
        local value = bfloat16.decode(source[source_offset + index])
        float_scratch[0] = forward_value(value)
        destination[destination_offset + index] = bfloat16.encode(float_scratch[0])
    end
end

function silu.backward(output, plan, gradient, original)
    local source = ffi.cast("uint16_t *", original.buffer.data)
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset, grad_offset = original.offset, gradient.offset
    local destination_offset = output.offset
    for index = 0, output.count - 1 do
        local value = bfloat16.decode(source[source_offset + index])
        destination[destination_offset + index] = backward_value(grad[grad_offset + index], value)
    end
end

return silu
