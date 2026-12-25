-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local float32 = ffi.typeof("float[1]")
local cpu = {}

local function bounds(plan, batch, group)
    local channels = plan.channels
    local after = plan.after
    local before = plan.before
    local group_size = before * plan.channels_per_group * after
    local first = ((batch * before) * channels + group * plan.channels_per_group) * after
    return first, group_size
end

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    if output.count == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local source_offset, destination_offset = input.offset, output.offset
    local before, channels, groups = plan.before, plan.channels, plan.groups
    local after, channels_per_group = plan.after, plan.channels_per_group
    local chunk = channels_per_group * after
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for batch = 0, plan.batch - 1 do
        for group = 0, groups - 1 do
            local first, group_size = bounds(plan, batch, group)
            local sum = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    sum = sum + source[source_offset + base + index]
                end
            end
            scratch[0] = sum / group_size
            local mean = scratch[0]
            local squares = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    local source_index = source_offset + base + index
                    local destination_index = destination_offset + base + index
                    local centered = source[source_index] - mean
                    destination[destination_index] = centered
                    centered = destination[destination_index]
                    squares = squares + centered * centered
                end
            end
            scratch[0] = squares / group_size
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local deviation = scratch[0]
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    local destination_index = destination_offset + base + index
                    destination[destination_index] = destination[destination_index] / deviation
                end
            end
        end
    end
end

function cpu.backward_input(output, plan, gradient, original)
    if output.count == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset, grad_offset, destination_offset = original.offset, gradient.offset, output.offset
    local before, channels, groups = plan.before, plan.channels, plan.groups
    local after, channels_per_group = plan.after, plan.channels_per_group
    local chunk = channels_per_group * after
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for batch = 0, plan.batch - 1 do
        for group = 0, groups - 1 do
            local first, group_size = bounds(plan, batch, group)
            local sum = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    sum = sum + source[source_offset + base + index]
                end
            end
            scratch[0] = sum / group_size
            local mean = scratch[0]
            local squares = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    local source_index = source_offset + base + index
                    local destination_index = destination_offset + base + index
                    local centered = source[source_index] - mean
                    destination[destination_index] = centered
                    centered = destination[destination_index]
                    squares = squares + centered * centered
                end
            end
            scratch[0] = squares / group_size
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local deviation = scratch[0]
            local divisor_sum = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    local destination_index = destination_offset + base + index
                    local centered = destination[destination_index]
                    scratch[0] = grad[grad_offset + base + index] / deviation
                    local direct = scratch[0]
                    local normalized = centered / deviation
                    destination[destination_index] = direct
                    divisor_sum = divisor_sum - direct * normalized
                end
            end
            scratch[0] = divisor_sum
            scratch[0] = scratch[0] / (2 * deviation)
            scratch[0] = scratch[0] / group_size
            local square_gradient = scratch[0]
            local correction_sum = 0
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    scratch[0] = source[source_offset + base + index] - mean
                    local centered = scratch[0]
                    local destination_index = destination_offset + base + index
                    local term = square_gradient * centered
                    local corrected = destination[destination_index] + (term + term)
                    destination[destination_index] = corrected
                    corrected = destination[destination_index]
                    correction_sum = correction_sum + corrected
                end
            end
            scratch[0] = correction_sum / group_size
            local mean_gradient = scratch[0]
            for position = 0, before - 1 do
                local base = first + position * channels * after
                for index = 0, chunk - 1 do
                    local destination_index = destination_offset + base + index
                    destination[destination_index] = destination[destination_index] - mean_gradient
                end
            end
        end
    end
end

return cpu
