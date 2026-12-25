-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local float32 = ffi.typeof("float[1]")

local cpu = {}

local function statistic(source, offset, width, rows, column, scratch)
    local sum = 0
    for row = 0, rows - 1 do sum = sum + source[offset + row * width + column] end
    scratch[0] = sum / rows
    local mean = scratch[0]
    local squares = 0
    for row = 0, rows - 1 do
        scratch[0] = source[offset + row * width + column] - mean
        local centered = scratch[0]
        scratch[0] = centered * centered
        squares = squares + scratch[0]
    end
    scratch[0] = squares / rows
    local variance = scratch[0]
    scratch[0] = variance + 0 -- preserve float32 value
    return mean, scratch[0]
end

function cpu.forward(output, plan, inputs)
    local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local width, rows = plan.width, plan.rows
    if output.count == 0 then return end
    local source, destination = input.buffer.data, output.buffer.data
    local scale, shift = weight.buffer.data, bias.buffer.data
    local mean_data, variance_data = mean_value.buffer.data, variance.buffer.data
    local source_offset, destination_offset = input.offset, output.offset
    local weight_offset, bias_offset = weight.offset, bias.offset
    local mean_offset, variance_offset = mean_value.offset, variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for column = 0, width - 1 do
        local mean, variance = statistic(source, source_offset, width, rows, column, scratch)
        mean_data[mean_offset + column] = mean
        variance_data[variance_offset + column] = variance
    end
    for column = 0, width - 1 do
        scratch[0] = variance_data[variance_offset + column] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local divisor = scratch[0]
        local mean = mean_data[mean_offset + column]
        local column_scale = scale[weight_offset + column]
        local column_shift = shift[bias_offset + column]
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local target_index = destination_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            destination[target_index] = centered / divisor
            destination[target_index] = destination[target_index] * column_scale
            destination[target_index] = destination[target_index] + column_shift
        end
    end
end

function cpu.backward_input(output, plan, gradient, input, weight, mean_value, variance)
    local width, rows = plan.width, plan.rows
    if output.count == 0 then return end
    local source, grad = input.buffer.data, gradient.buffer.data
    local destination, scale = output.buffer.data, weight.buffer.data
    local mean_data, variance_data = mean_value.buffer.data, variance.buffer.data
    local source_offset, grad_offset = input.offset, gradient.offset
    local destination_offset = output.offset
    local weight_offset, mean_offset, variance_offset = weight.offset, mean_value.offset, variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for column = 0, width - 1 do
        scratch[0] = variance_data[variance_offset + column] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local divisor = scratch[0]
        local mean = mean_data[mean_offset + column]
        local column_scale = scale[weight_offset + column]
        local sum_dy, sum_dyn = 0, 0
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local grad_index = grad_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            scratch[0] = grad[grad_index] * column_scale
            local dy = scratch[0]
            sum_dy = sum_dy + dy
            scratch[0] = dy * normalized
            sum_dyn = sum_dyn + scratch[0]
        end
        scratch[0] = sum_dy / rows
        local mean_dy = scratch[0]
        scratch[0] = sum_dyn / rows
        local mean_dyn = scratch[0]
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local grad_index = grad_offset + row * width + column
            local target_index = destination_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            scratch[0] = grad[grad_index] * column_scale
            local dy = scratch[0]
            scratch[0] = dy - mean_dy - normalized * mean_dyn
            destination[target_index] = scratch[0] / divisor
        end
    end
end

function cpu.backward_weight(weight_output, bias_output, plan, gradient, input, mean_value, variance)
    local width, rows = plan.width, plan.rows
    local weight_destination, bias_destination = weight_output.buffer.data, bias_output.buffer.data
    local weight_output_offset, bias_output_offset = weight_output.offset, bias_output.offset
    for column = 0, width - 1 do
        weight_destination[weight_output_offset + column] = 0
        bias_destination[bias_output_offset + column] = 0
    end
    if gradient.count == 0 then return end
    local source, grad = input.buffer.data, gradient.buffer.data
    local mean_data, variance_data = mean_value.buffer.data, variance.buffer.data
    local source_offset, grad_offset = input.offset, gradient.offset
    local mean_offset, variance_offset = mean_value.offset, variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for column = 0, width - 1 do
        scratch[0] = variance_data[variance_offset + column] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local divisor = scratch[0]
        local mean = mean_data[mean_offset + column]
        local weight_total, bias_total = 0, 0
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local grad_index = grad_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            local g = grad[grad_index]
            weight_total = weight_total + g * normalized
            bias_total = bias_total + g
        end
        weight_destination[weight_output_offset + column] = weight_total
        bias_destination[bias_output_offset + column] = bias_total
    end
end


function cpu.forward_plain(output, plan, inputs)
    local input, mean_value, variance = inputs[1], inputs[2], inputs[3]
    local width, rows = plan.width, plan.rows
    if output.count == 0 then return end
    local source, destination = input.buffer.data, output.buffer.data
    local mean_data, variance_data = mean_value.buffer.data, variance.buffer.data
    local source_offset, destination_offset = input.offset, output.offset
    local mean_offset, variance_offset = mean_value.offset, variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for column = 0, width - 1 do
        local mean, variance_value = statistic(source, source_offset, width, rows, column, scratch)
        mean_data[mean_offset + column] = mean
        variance_data[variance_offset + column] = variance_value
    end
    for column = 0, width - 1 do
        scratch[0] = variance_data[variance_offset + column] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local divisor = scratch[0]
        local mean = mean_data[mean_offset + column]
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local target_index = destination_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            destination[target_index] = scratch[0]
        end
    end
end

function cpu.backward_input_plain(output, plan, gradient, input, mean_value, variance)
    local width, rows = plan.width, plan.rows
    if output.count == 0 then return end
    local source, grad = input.buffer.data, gradient.buffer.data
    local destination = output.buffer.data
    local mean_data, variance_data = mean_value.buffer.data, variance.buffer.data
    local source_offset, grad_offset = input.offset, gradient.offset
    local destination_offset = output.offset
    local mean_offset, variance_offset = mean_value.offset, variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for column = 0, width - 1 do
        scratch[0] = variance_data[variance_offset + column] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local divisor = scratch[0]
        local mean = mean_data[mean_offset + column]
        local sum_dy, sum_dyn = 0, 0
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local grad_index = grad_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            local dy = grad[grad_index]
            sum_dy = sum_dy + dy
            scratch[0] = dy * normalized
            sum_dyn = sum_dyn + scratch[0]
        end
        scratch[0] = sum_dy / rows
        local mean_dy = scratch[0]
        scratch[0] = sum_dyn / rows
        local mean_dyn = scratch[0]
        for row = 0, rows - 1 do
            local source_index = source_offset + row * width + column
            local grad_index = grad_offset + row * width + column
            local target_index = destination_offset + row * width + column
            scratch[0] = source[source_index] - mean
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            scratch[0] = grad[grad_index] - mean_dy - normalized * mean_dyn
            destination[target_index] = scratch[0] / divisor
        end
    end
end

return cpu
