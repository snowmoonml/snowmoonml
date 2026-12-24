-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local float32 = ffi.typeof("float[1]")

local cpu = {}

local function inverse_rms(source, offset, width, epsilon, scratch)
    local sum = 0
    for column = 0, width - 1 do
        local value = source[offset + column]
        scratch[0] = value * value
        sum = sum + scratch[0]
    end
    scratch[0] = sum / width
    scratch[0] = scratch[0] + epsilon
    scratch[0] = math.sqrt(scratch[0])
    scratch[0] = 1 / scratch[0]
    return scratch[0]
end

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local scratch = ffi.new(float32)
    scratch[0] = plan.epsilon
    local epsilon = scratch[0]
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        local inverse = inverse_rms(source, source_base, width, epsilon, scratch)
        for column = 0, width - 1 do
            destination[target_base + column] = source[source_base + column] * inverse
        end
    end
end

function cpu.backward(output, plan, gradient, original)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local scratch = ffi.new(float32)
    scratch[0] = plan.epsilon
    local epsilon = scratch[0]
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        local target_base = destination_offset + row * width
        local inverse = inverse_rms(source, source_base, width, epsilon, scratch)
        local dot = 0
        for column = 0, width - 1 do
            dot = dot + grad[grad_base + column] * source[source_base + column]
        end
        local coefficient = inverse * inverse * inverse * dot / width
        for column = 0, width - 1 do
            destination[target_base + column] =
                inverse * grad[grad_base + column] - source[source_base + column] * coefficient
        end
    end
end

return cpu
