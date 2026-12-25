-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local cpu = {}
local bfloat16 = dtype.resolve("bfloat16")
local float_scratch = ffi.typeof("float[1]")()

local scale = math.sqrt(2 / math.pi)
local cubic = 0.044715

local function input_at(input, bits, index)
    if bits then return bfloat16.decode(bits[index]) end
    return input[index]
end

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    local source = input.buffer.data
    local source_bits = input.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", source) or nil
    local destination = output.buffer.data
    local destination_bits = output.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", destination) or nil
    local source_offset = input.offset
    local destination_offset = output.offset
    local count = output.count
    for index = 0, count - 1 do
        local value = input_at(source, source_bits, source_offset + index)
        local inner = scale * (value + cubic * value * value * value)
        local result = 0.5 * value * (1 + math.tanh(inner))
        if destination_bits then
            float_scratch[0] = result
            destination_bits[destination_offset + index] = bfloat16.encode(float_scratch[0])
        else
            destination[destination_offset + index] = result
        end
    end
end

function cpu.backward(output, plan, gradient, original)
    local source = original.buffer.data
    local source_bits = original.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", source) or nil
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local count = output.count
    for index = 0, count - 1 do
        local value = input_at(source, source_bits, source_offset + index)
        local inner = scale * (value + cubic * value * value * value)
        local tanh = math.tanh(inner)
        local slope = 0.5 * (1 + tanh)
            + 0.5 * value * (1 - tanh * tanh) * scale * (1 + 3 * cubic * value * value)
        destination[destination_offset + index] = grad[grad_offset + index] * slope
    end
end

return cpu
