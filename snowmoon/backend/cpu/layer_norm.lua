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


function cpu.forward_affine(output, plan, inputs)
    local input, weight, bias = inputs[1], inputs[2], inputs[3]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local shift = bias.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
    local bias_offset = bias.offset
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
            destination[target_base + column] = destination[target_base + column] * scale[weight_offset + column]
            destination[target_base + column] = destination[target_base + column] + shift[bias_offset + column]
        end
    end
end

function cpu.backward_affine_input(output, plan, gradient, original, weight)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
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
            scratch[0] = grad[grad_base + column] * scale[weight_offset + column]
            local direct = scratch[0] / deviation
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
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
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

function cpu.backward_affine_weight(weight_output, bias_output, plan, gradient, original)
    local width = plan.width
    local rows = gradient.count / width
    local weight_destination = weight_output.buffer.data
    local bias_destination = bias_output.buffer.data
    local weight_output_offset = weight_output.offset
    local bias_output_offset = bias_output.offset
    for column = 0, width - 1 do
        weight_destination[weight_output_offset + column] = 0
        bias_destination[bias_output_offset + column] = 0
    end
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    local weight_accumulator = ffi.new("double[?]", width)
    local bias_accumulator = ffi.new("double[?]", width)
    for column = 0, width - 1 do
        weight_accumulator[column] = 0
        bias_accumulator[column] = 0
    end
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        local mean = row_statistics(source, source_base, width, epsilon, scratch)
        local squares = 0
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
            squares = squares + centered * centered
        end
        scratch[0] = squares / width
        scratch[0] = scratch[0] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local deviation = scratch[0]
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
            scratch[0] = centered / deviation
            local normalized = scratch[0]
            local upstream = grad[grad_base + column]
            weight_accumulator[column] = weight_accumulator[column] + upstream * normalized
            bias_accumulator[column] = bias_accumulator[column] + upstream
        end
    end
    for column = 0, width - 1 do
        weight_destination[weight_output_offset + column] = weight_accumulator[column]
        bias_destination[bias_output_offset + column] = bias_accumulator[column]
    end
end


local function group_channel(plan, group, chunk_index)
    return group * plan.channels_per_group + math.floor(chunk_index / plan.after)
end

function cpu.forward_group_affine(output, plan, inputs)
    local input, weight, bias = inputs[1], inputs[2], inputs[3]
    local batches, before = plan.batch, plan.before
    local channels, groups, channels_per_group = plan.channels, plan.groups, plan.channels_per_group
    local after = plan.after
    local chunk = channels_per_group * after
    local group_size = before * chunk
    if output.count == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local shift = bias.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
    local bias_offset = bias.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for batch = 0, batches - 1 do
        for group = 0, groups - 1 do
            local sum = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do sum = sum + source[source_offset + base + index] end
            end
            scratch[0] = sum / group_size
            local mean = scratch[0]
            local squares = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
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
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do
                    local channel = group_channel(plan, group, index)
                    local destination_index = destination_offset + base + index
                    destination[destination_index] = destination[destination_index] / deviation
                    destination[destination_index] = destination[destination_index] * scale[weight_offset + channel]
                    destination[destination_index] = destination[destination_index] + shift[bias_offset + channel]
                end
            end
        end
    end
end

function cpu.backward_group_affine_input(output, plan, gradient, original, weight)
    local batches, before = plan.batch, plan.before
    local channels, groups, channels_per_group = plan.channels, plan.groups, plan.channels_per_group
    local after = plan.after
    local chunk = channels_per_group * after
    local group_size = before * chunk
    if output.count == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for batch = 0, batches - 1 do
        for group = 0, groups - 1 do
            local sum = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do sum = sum + source[source_offset + base + index] end
            end
            scratch[0] = sum / group_size
            local mean = scratch[0]
            local squares = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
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
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do
                    local channel = group_channel(plan, group, index)
                    local destination_index = destination_offset + base + index
                    local centered = destination[destination_index]
                    scratch[0] = grad[grad_offset + base + index] * scale[weight_offset + channel]
                    local direct = scratch[0] / deviation
                    local normalized = centered / deviation
                    destination[destination_index] = direct
                    direct = destination[destination_index]
                    divisor_sum = divisor_sum - direct * normalized
                end
            end
            scratch[0] = divisor_sum
            scratch[0] = scratch[0] / (2 * deviation)
            scratch[0] = scratch[0] / group_size
            local square_gradient = scratch[0]
            local correction_sum = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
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
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do
                    local destination_index = destination_offset + base + index
                    destination[destination_index] = destination[destination_index] - mean_gradient
                end
            end
        end
    end
end

function cpu.backward_group_affine_weight(weight_output, bias_output, plan, gradient, original)
    local batches, before = plan.batch, plan.before
    local channels, groups, channels_per_group = plan.channels, plan.groups, plan.channels_per_group
    local after = plan.after
    local chunk = channels_per_group * after
    local group_size = before * chunk
    local weight_destination = weight_output.buffer.data
    local bias_destination = bias_output.buffer.data
    local weight_output_offset = weight_output.offset
    local bias_output_offset = bias_output.offset
    for channel = 0, channels - 1 do
        weight_destination[weight_output_offset + channel] = 0
        bias_destination[bias_output_offset + channel] = 0
    end
    if gradient.count == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    local weight_accumulator = ffi.new("double[?]", channels)
    local bias_accumulator = ffi.new("double[?]", channels)
    for channel = 0, channels - 1 do
        weight_accumulator[channel] = 0
        bias_accumulator[channel] = 0
    end
    for batch = 0, batches - 1 do
        for group = 0, groups - 1 do
            local sum = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do sum = sum + source[source_offset + base + index] end
            end
            scratch[0] = sum / group_size
            local mean = scratch[0]
            local squares = 0
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do
                    scratch[0] = source[source_offset + base + index] - mean
                    local centered = scratch[0]
                    squares = squares + centered * centered
                end
            end
            scratch[0] = squares / group_size
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local deviation = scratch[0]
            for position = 0, before - 1 do
                local base = ((batch * before + position) * channels + group * channels_per_group) * after
                for index = 0, chunk - 1 do
                    local channel = group_channel(plan, group, index)
                    scratch[0] = source[source_offset + base + index] - mean
                    local centered = scratch[0]
                    scratch[0] = centered / deviation
                    local normalized = scratch[0]
                    local upstream = grad[grad_offset + base + index]
                    weight_accumulator[channel] = weight_accumulator[channel] + upstream * normalized
                    bias_accumulator[channel] = bias_accumulator[channel] + upstream
                end
            end
        end
    end
    for channel = 0, channels - 1 do
        weight_destination[weight_output_offset + channel] = weight_accumulator[channel]
        bias_destination[bias_output_offset + channel] = bias_accumulator[channel]
    end
end


function cpu.batch_norm_eval_forward(output, plan, inputs)
    local input, weight, bias, mean_value, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local shift = bias.buffer.data
    local mean = mean_value.buffer.data
    local variance_data = variance.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
    local bias_offset = bias.offset
    local mean_offset = mean_value.offset
    local variance_offset = variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        for column = 0, width - 1 do
            scratch[0] = variance_data[variance_offset + column]
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local divisor = scratch[0]
            scratch[0] = source[source_base + column] - mean[mean_offset + column]
            local centered = scratch[0]
            destination[target_base + column] = centered / divisor
            destination[target_base + column] = destination[target_base + column] * scale[weight_offset + column]
            destination[target_base + column] = destination[target_base + column] + shift[bias_offset + column]
        end
    end
end

function cpu.batch_norm_eval_backward_input(output, plan, gradient, original, weight, variance)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local variance_data = variance.buffer.data
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
    local variance_offset = variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local grad_base = grad_offset + row * width
        local target_base = destination_offset + row * width
        for column = 0, width - 1 do
            scratch[0] = variance_data[variance_offset + column]
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local divisor = scratch[0]
            scratch[0] = grad[grad_base + column] * scale[weight_offset + column]
            local effective = scratch[0]
            destination[target_base + column] = effective / divisor
        end
    end
end

function cpu.batch_norm_eval_backward_weight(weight_output, bias_output, plan, gradient, original, mean_value, variance)
    local width = plan.width
    local rows = gradient.count / width
    local weight_destination = weight_output.buffer.data
    local bias_destination = bias_output.buffer.data
    local weight_output_offset = weight_output.offset
    local bias_output_offset = bias_output.offset
    for column = 0, width - 1 do
        weight_destination[weight_output_offset + column] = 0
        bias_destination[bias_output_offset + column] = 0
    end
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local mean = mean_value.buffer.data
    local variance_data = variance.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local mean_offset = mean_value.offset
    local variance_offset = variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    local weight_accumulator = ffi.new("double[?]", width)
    local bias_accumulator = ffi.new("double[?]", width)
    for column = 0, width - 1 do
        weight_accumulator[column] = 0
        bias_accumulator[column] = 0
    end
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        for column = 0, width - 1 do
            scratch[0] = variance_data[variance_offset + column]
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local divisor = scratch[0]
            scratch[0] = source[source_base + column] - mean[mean_offset + column]
            local centered = scratch[0]
            scratch[0] = centered / divisor
            local normalized = scratch[0]
            local upstream = grad[grad_base + column]
            weight_accumulator[column] = weight_accumulator[column] + upstream * normalized
            bias_accumulator[column] = bias_accumulator[column] + upstream
        end
    end
    for column = 0, width - 1 do
        weight_destination[weight_output_offset + column] = weight_accumulator[column]
        bias_destination[bias_output_offset + column] = bias_accumulator[column]
    end
end


function cpu.forward_weight(output, plan, inputs)
    local input, weight = inputs[1], inputs[2]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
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
            destination[target_base + column] = destination[target_base + column] * scale[weight_offset + column]
        end
    end
end

function cpu.backward_weight_input(output, plan, gradient, original, weight)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local scale = weight.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local weight_offset = weight.offset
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
            scratch[0] = grad[grad_base + column] * scale[weight_offset + column]
            local direct = scratch[0] / deviation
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
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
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

function cpu.backward_weight_weight(output, plan, gradient, original)
    local width = plan.width
    local rows = gradient.count / width
    local destination = output.buffer.data
    local output_offset = output.offset
    for column = 0, width - 1 do destination[output_offset + column] = 0 end
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    local accumulator = ffi.new("double[?]", width)
    for column = 0, width - 1 do accumulator[column] = 0 end
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        local mean = row_statistics(source, source_base, width, epsilon, scratch)
        local squares = 0
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
            squares = squares + centered * centered
        end
        scratch[0] = squares / width
        scratch[0] = scratch[0] + epsilon
        scratch[0] = math.sqrt(scratch[0])
        local deviation = scratch[0]
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - mean
            local centered = scratch[0]
            scratch[0] = centered / deviation
            local normalized = scratch[0]
            accumulator[column] = accumulator[column] + grad[grad_base + column] * normalized
        end
    end
    for column = 0, width - 1 do destination[output_offset + column] = accumulator[column] end
end


function cpu.batch_norm_eval_forward_plain(output, plan, inputs)
    local input, mean_value, variance = inputs[1], inputs[2], inputs[3]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local mean = mean_value.buffer.data
    local variance_data = variance.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local mean_offset = mean_value.offset
    local variance_offset = variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        for column = 0, width - 1 do
            scratch[0] = variance_data[variance_offset + column]
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            local divisor = scratch[0]
            scratch[0] = source[source_base + column] - mean[mean_offset + column]
            destination[target_base + column] = scratch[0] / divisor
        end
    end
end

function cpu.batch_norm_eval_backward_input_plain(output, plan, gradient, variance)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local variance_data = variance.buffer.data
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local variance_offset = variance.offset
    local epsilon = plan.epsilon
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local grad_base = grad_offset + row * width
        local target_base = destination_offset + row * width
        for column = 0, width - 1 do
            scratch[0] = variance_data[variance_offset + column]
            scratch[0] = scratch[0] + epsilon
            scratch[0] = math.sqrt(scratch[0])
            destination[target_base + column] = grad[grad_base + column] / scratch[0]
        end
    end
end

return cpu
