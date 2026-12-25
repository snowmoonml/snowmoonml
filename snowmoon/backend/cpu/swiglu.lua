-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local cpu = {}
local bfloat16 = dtype.resolve("bfloat16")
local float_scratch = ffi.typeof("float[1]")()

local function value_at(data, bits, index)
    if bits then return bfloat16.decode(bits[index]) end
    return data[index]
end

local function silu(x)
    if x >= 0 then return x / (1 + math.exp(-x)) end
    local half = math.exp(x / 2)
    return (x * half) * half / (1 + half * half)
end

local function silu_backward(dy, x)
    if x >= 0 then
        local exponential = math.exp(-x)
        local denominator = 1 + exponential
        return dy * ((1 + x * exponential / denominator) / denominator)
    end
    local half = math.exp(x / 2)
    local denominator = 1 + half * half
    return dy * (((1 + x / denominator) * half) * half / denominator)
end

function cpu.forward(output, plan, inputs)
    local gate = inputs[1].buffer.data
    local up = inputs[2].buffer.data
    local gate_bits = inputs[1].buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", gate) or nil
    local up_bits = inputs[2].buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", up) or nil
    local destination = output.buffer.data
    local destination_bits = output.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", destination) or nil
    local gate_offset, up_offset = inputs[1].offset, inputs[2].offset
    local destination_offset = output.offset
    for index = 0, output.count - 1 do
        local value = value_at(gate, gate_bits, gate_offset + index)
        local up_value = value_at(up, up_bits, up_offset + index)
        local result = silu(value) * up_value
        if destination_bits then
            float_scratch[0] = result
            destination_bits[destination_offset + index] = bfloat16.encode(float_scratch[0])
        else
            destination[destination_offset + index] = result
        end
    end
end

function cpu.backward(output, up_output, gate_state, up_state, gradient_state)
    local gate = gate_state.buffer.data
    local up = up_state.buffer.data
    local gate_bits = gate_state.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", gate) or nil
    local up_bits = up_state.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", up) or nil
    local gradient = gradient_state.buffer.data
    local destination = output.buffer.data
    local up_destination = up_output.buffer.data
    local gate_offset, up_offset, gradient_offset = gate_state.offset, up_state.offset, gradient_state.offset
    local destination_offset, up_destination_offset = output.offset, up_output.offset
    for index = 0, output.count - 1 do
        local gate_value = value_at(gate, gate_bits, gate_offset + index)
        local up_value = value_at(up, up_bits, up_offset + index)
        local upstream = gradient[gradient_offset + index]
        local activated = silu(gate_value)
        destination[destination_offset + index] = silu_backward(upstream * up_value, gate_value)
        up_destination[up_destination_offset + index] = upstream * activated
    end
end

return cpu
