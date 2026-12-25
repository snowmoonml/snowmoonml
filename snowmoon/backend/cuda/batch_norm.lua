-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local batch_norm = {}

local function arguments(output, plan, inputs)
    local input, weight, bias, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    return ffi.new("sm_batch_norm_eval[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        weight = weight.buffer.data + weight.offset,
        bias = bias.buffer.data + bias.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function batch_norm.forward(output, plan, inputs)
    compiler.enqueue("sm_batch_norm_eval_forward", plan.count,
        arguments(output, plan, inputs), output, { inputs, plan })
end

function batch_norm.backward_input(output, plan, gradient, inputs)
    local input, weight, _, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local args = ffi.new("sm_batch_norm_eval[1]", {{
        input = input.buffer.data + input.offset,
        weight = weight.buffer.data + weight.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        gradient = gradient.buffer.data + gradient.offset,
        input_gradient = output.buffer.data,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_eval_backward_input", plan.count, args, output,
        { gradient, input, weight, mean, variance, plan })
end

function batch_norm.backward_weight(weight_gradient, bias_gradient, plan, gradient, inputs)
    local input, _, _, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local args = ffi.new("sm_batch_norm_eval[1]", {{
        input = input.buffer.data + input.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        gradient = gradient.buffer.data + gradient.offset,
        weight_gradient = weight_gradient.buffer.data,
        bias_gradient = bias_gradient.buffer.data,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_eval_backward_weight", plan.width, args, weight_gradient,
        { bias_gradient, gradient, input, mean, variance, plan })
end


function batch_norm.forward_plain(output, plan, inputs)
    local input, mean, variance = inputs[1], inputs[2], inputs[3]
    local args = ffi.new("sm_batch_norm_eval[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        mean = mean.buffer.data + mean.offset, variance = variance.buffer.data + variance.offset,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_eval_forward", plan.count, args, output, { inputs, plan })
end

function batch_norm.backward_input_plain(output, plan, gradient, inputs)
    local input, _, variance = inputs[1], inputs[2], inputs[3]
    local args = ffi.new("sm_batch_norm_eval[1]", {{
        input = input.buffer.data + input.offset,
        variance = variance.buffer.data + variance.offset,
        gradient = gradient.buffer.data + gradient.offset,
        input_gradient = output.buffer.data,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_eval_backward_input", plan.count, args, output,
        { gradient, input, variance, plan })
end


local function train_arguments(output, plan, inputs)
    local input, weight, bias, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    return ffi.new("sm_batch_norm_train[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        weight = weight.buffer.data + weight.offset,
        bias = bias.buffer.data + bias.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        mean_output = mean.buffer.data + mean.offset,
        variance_output = variance.buffer.data + variance.offset,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function batch_norm.forward_training(output, plan, inputs)
    compiler.enqueue("sm_batch_norm_train_stats", plan.width,
        train_arguments(output, plan, inputs), output, { inputs, plan })
    compiler.enqueue("sm_batch_norm_train_output", plan.count,
        train_arguments(output, plan, inputs), output, { inputs, plan })
end

function batch_norm.backward_training_input(output, plan, gradient, inputs)
    local input, weight, _, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local args = ffi.new("sm_batch_norm_train[1]", {{
        input = input.buffer.data + input.offset,
        weight = weight.buffer.data + weight.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        gradient = gradient.buffer.data + gradient.offset,
        input_gradient = output.buffer.data,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_train_backward_input", plan.width, args, output,
        { gradient, input, weight, mean, variance, plan })
end

local function train_plain_arguments(output, plan, input, mean, variance, gradient, input_gradient)
    return ffi.new("sm_batch_norm_train[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        mean_output = mean.buffer.data + mean.offset,
        variance_output = variance.buffer.data + variance.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        input_gradient = input_gradient and input_gradient.buffer.data or nil,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function batch_norm.forward_training_plain(output, plan, inputs)
    local input, mean, variance = inputs[1], inputs[2], inputs[3]
    compiler.enqueue("sm_batch_norm_train_stats", plan.width,
        train_plain_arguments(output, plan, input, mean, variance), output, { inputs, plan })
    compiler.enqueue("sm_batch_norm_train_output", plan.count,
        train_plain_arguments(output, plan, input, mean, variance), output, { inputs, plan })
end

function batch_norm.backward_training_input_plain(output, plan, gradient, inputs)
    local input, mean, variance = inputs[1], inputs[2], inputs[3]
    compiler.enqueue("sm_batch_norm_train_backward_input", plan.width,
        train_plain_arguments(output, plan, input, mean, variance, gradient, output), output,
        { gradient, input, mean, variance, plan })
end

function batch_norm.backward_training_weight(weight_gradient, bias_gradient, plan, gradient, inputs)
    local input, _, _, mean, variance = inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]
    local args = ffi.new("sm_batch_norm_train[1]", {{
        input = input.buffer.data + input.offset,
        mean = mean.buffer.data + mean.offset,
        variance = variance.buffer.data + variance.offset,
        gradient = gradient.buffer.data + gradient.offset,
        weight_gradient = weight_gradient.buffer.data,
        bias_gradient = bias_gradient.buffer.data,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
    compiler.enqueue("sm_batch_norm_train_backward_weight", plan.width, args, weight_gradient,
        { bias_gradient, gradient, input, mean, variance, plan })
end

return batch_norm
