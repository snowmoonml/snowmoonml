-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local float32 = ffi.typeof("float[1]")

local cpu = {}

-- Keep intermediate rounding aligned with the CUDA row kernels and the
-- float32 tensor composition: sums accumulate in double order, then each
-- mean/variance/deviation and stored tensor value is rounded to float32.
local function row_statistics(source, offset, width, epsilon, scratch)
    local sum = 0
    for column = 0, width - 1 do sum = sum + source[offset + column] end
    scratch[0] = sum / width
    local mean = scratch[0]
    return mean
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
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        local mean = row_statistics(source, source_base, width, epsilon, scratch)
        local squares = 0
        for column = 0, width - 1 do
            local centered = source[source_base + column] - mean
            destination[target_base + column] = centered
            centered = destination[target_base + column]
            squares = squares + centered * centered
        end
        scratch[0] = squares / width
        scratch[0] = scratch[0] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local deviation = scratch[0]
        for column = 0, width - 1 do
            destination[target_base + column] = destination[target_base + column] / deviation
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
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        local target_base = destination_offset + row * width
        local mean = row_statistics(source, source_base, width, epsilon, scratch)
        local squares = 0
        for column = 0, width - 1 do
            local centered = source[source_base + column] - mean
            destination[target_base + column] = centered
            centered = destination[target_base + column]
            squares = squares + centered * centered
        end
        scratch[0] = squares / width
        scratch[0] = scratch[0] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local deviation = scratch[0]
        local divisor_sum = 0
        for column = 0, width - 1 do
            local centered = destination[target_base + column]
            local direct = grad[grad_base + column] / deviation
            local normalized = centered / deviation
            destination[target_base + column] = direct
            direct = destination[target_base + column]
            divisor_sum = divisor_sum - direct * normalized
        end
        scratch[0] = divisor_sum
        scratch[0] = scratch[0] / (2 * deviation)
        scratch[0] = scratch[0] / width
        local square_gradient = scratch[0]
        local correction_sum = 0
        for column = 0, width - 1 do
            local centered = source[source_base + column] - mean
            scratch[0] = centered
            centered = scratch[0]
            local term = square_gradient * centered
            local corrected = destination[target_base + column] + (term + term)
            destination[target_base + column] = corrected
            corrected = destination[target_base + column]
            correction_sum = correction_sum + corrected
        end
        scratch[0] = correction_sum / width
        local mean_gradient = scratch[0]
        for column = 0, width - 1 do
            destination[target_base + column] = destination[target_base + column] - mean_gradient
        end
    end
end

return cpu
