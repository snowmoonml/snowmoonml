-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}

local scale = math.sqrt(2 / math.pi)
local cubic = 0.044715

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    local source = input.buffer.data
    local destination = output.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local count = output.count
    for index = 0, count - 1 do
        local value = source[source_offset + index]
        local inner = scale * (value + cubic * value * value * value)
        destination[destination_offset + index] =
            0.5 * value * (1 + math.tanh(inner))
    end
end

function cpu.backward(output, plan, gradient, original)
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local count = output.count
    for index = 0, count - 1 do
        local value = source[source_offset + index]
        local inner = scale * (value + cubic * value * value * value)
        local tanh = math.tanh(inner)
        local slope = 0.5 * (1 + tanh)
            + 0.5 * value * (1 - tanh * tanh) * scale * (1 + 3 * cubic * value * value)
        destination[destination_offset + index] = grad[grad_offset + index] * slope
    end
end

return cpu
