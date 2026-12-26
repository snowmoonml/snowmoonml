-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local layer_norm = { max_width = 512 }
local float32 = dtype.resolve("float32")

local function arguments(output, plan, input, original)
    local width, rank = plan.width, #input.shape
    local rows = output.count / width
    return ffi.new("sm_layer_norm[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        centered = not plan.recompute and plan.statistics or nil,
        mean = plan.recompute and plan.statistics or nil,
        deviation = plan.statistics + (plan.recompute and rows or output.count),
        original = original and original.buffer.data + original.offset or nil,
        weight = nil, bias = nil, dbias = nil,
        rows = rows, width = width,
        row_stride = rank == 2 and input.strides[1] or 0,
        column_stride = input.strides[rank], epsilon = plan.epsilon,
    }})
end

local function affine_arguments(output, plan, input, weight, bias)
    local width, rank = plan.width, #input.shape
    local rows = output.count / width
    return ffi.new("sm_layer_norm[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        centered = nil, mean = nil, deviation = nil, original = nil,
        weight = weight.buffer.data + weight.offset,
        bias = bias and (bias.buffer.data + bias.offset) or nil,
        rows = rows, width = width,
        row_stride = rank == 2 and input.strides[1] or 0,
        column_stride = input.strides[rank], epsilon = plan.epsilon,
    }})
end

function layer_norm.forward(output, plan, inputs)
    local rows = output.count / plan.width
    plan.statistics = memory.allocate((plan.recompute and rows or output.count) + rows, float32, "cuda")
    local kernel = plan.width <= 128 and "sm_layer_norm_forward" or "sm_layer_norm_wide_forward"
    compiler.enqueue(kernel, rows * 32, arguments(output, plan, inputs[1]), output, { inputs, plan })
end

function layer_norm.forward_affine(output, plan, inputs)
    local rows = output.count / plan.width
    local kernel = plan.width <= 128 and "sm_layer_norm_forward" or "sm_layer_norm_wide_forward"
    compiler.enqueue(kernel, rows * 32,
        affine_arguments(output, plan, inputs[1], inputs[2], inputs[3]), output, { inputs, plan })
end

function layer_norm.forward_affine_training(output, plan, inputs)
    local rows = output.count / plan.width
    plan.statistics = memory.allocate(output.count + rows, float32, "cuda")
    local args = arguments(output, plan, inputs[1])
    args[0].weight = inputs[2].buffer.data + inputs[2].offset
    args[0].bias = inputs[3].buffer.data + inputs[3].offset
    local kernel = plan.width <= 128 and "sm_layer_norm_forward" or "sm_layer_norm_wide_forward"
    compiler.enqueue(kernel, rows * 32, args, output, { inputs, plan })
end

function layer_norm.forward_weighted_training(output, plan, inputs)
    local rows = output.count / plan.width
    plan.statistics = memory.allocate((plan.recompute and rows or output.count) + rows, float32, "cuda")
    local args = arguments(output, plan, inputs[1])
    args[0].weight = inputs[2].buffer.data + inputs[2].offset
    local kernel = plan.width <= 128 and "sm_layer_norm_forward" or "sm_layer_norm_wide_forward"
    compiler.enqueue(kernel, rows * 32, args, output, { inputs, plan })
end

function layer_norm.backward_affine_input(output, plan, gradient, weight, original)
    local args = arguments(output, plan, gradient, original)
    args[0].weight = weight.buffer.data + weight.offset
    local kernel = plan.width <= 128 and "sm_layer_norm_affine_backward"
        or "sm_layer_norm_affine_wide_backward"
    local owners = original and { original, gradient, weight, plan } or { gradient, weight, plan }
    compiler.enqueue(kernel, plan.rows * 32, args, output, owners)
end

function layer_norm.backward_weight(dweight, dbias, plan, gradient, original)
    local centered, mean, deviation_offset = nil, nil, plan.count
    if plan.recompute then
        mean, deviation_offset = plan.statistics, plan.rows
    else
        centered = plan.statistics
    end
    local args = ffi.new("sm_layer_norm[1]", {{
        output = dweight.buffer.data, input = gradient.buffer.data + gradient.offset,
        centered = centered, mean = mean,
        deviation = plan.statistics + deviation_offset,
        original = original and (original.buffer.data + original.offset) or nil,
        dbias = dbias and dbias.buffer.data or nil,
        rows = plan.rows, width = plan.width, row_stride = plan.width, column_stride = 1,
        epsilon = plan.epsilon,
    }})
    local owners
    if dbias ~= nil then
        owners = original and { dbias, original, gradient, plan } or { dbias, gradient, plan }
    else
        owners = original and { original, gradient, plan } or { gradient, plan }
    end
    compiler.enqueue("sm_layer_norm_weight_backward", plan.width, args, dweight, owners)
end

function layer_norm.backward(output, plan, gradient, original)
    local rows = output.count / plan.width
    local kernel = plan.width <= 128 and "sm_layer_norm_backward" or "sm_layer_norm_wide_backward"
    compiler.enqueue(kernel, rows * 32, arguments(output, plan, gradient, original), output, { gradient, plan, original })
end


local function bf16_arguments(output, plan, input, weight, bias, statistics)
    local width, rank = plan.width, #input.shape
    local rows = output.count / width
    return ffi.new("sm_layer_norm_bf16[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        weight = weight.buffer.data + weight.offset,
        bias = bias and (bias.buffer.data + bias.offset) or nil,
        centered = statistics,
        deviation = statistics and (statistics + output.count) or nil,
        rows = rows, width = width,
        row_stride = rank == 2 and input.strides[1] or 0,
        column_stride = input.strides[rank], epsilon = plan.epsilon,
    }})
end

function layer_norm.forward_bf16(output, plan, inputs)
    local rows = output.count / plan.width
    local kernel = plan.width <= 128 and "sm_layer_norm_bf16_forward" or "sm_layer_norm_bf16_wide_forward"
    compiler.enqueue(kernel, rows * 32,
        bf16_arguments(output, plan, inputs[1], inputs[2], inputs[3], nil), output, { inputs, plan })
end

function layer_norm.forward_bf16_training(output, plan, inputs)
    local rows = output.count / plan.width
    plan.statistics = memory.allocate(output.count + rows, float32, "cuda")
    local kernel = plan.width <= 128 and "sm_layer_norm_bf16_forward" or "sm_layer_norm_bf16_wide_forward"
    compiler.enqueue(kernel, rows * 32,
        bf16_arguments(output, plan, inputs[1], inputs[2], inputs[3], plan.statistics), output, { inputs, plan })
end

function layer_norm.backward_bf16_input(output, plan, gradient, weight)
    local args = ffi.new("sm_layer_norm_bf16[1]", {{
        output = output.buffer.data, gradient = gradient.buffer.data + gradient.offset,
        weight = weight.buffer.data + weight.offset,
        centered = plan.statistics, deviation = plan.statistics + plan.count,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
    }})
    local kernel = plan.width <= 128 and "sm_layer_norm_bf16_affine_backward"
        or "sm_layer_norm_bf16_affine_wide_backward"
    compiler.enqueue(kernel, plan.rows * 32, args, output, { gradient, weight, plan })
end

function layer_norm.backward_bf16_weight(dweight, dbias, plan, gradient)
    local args = ffi.new("sm_layer_norm_bf16[1]", {{
        gradient = gradient.buffer.data + gradient.offset,
        centered = plan.statistics, deviation = plan.statistics + plan.count,
        dweight = dweight.buffer.data, dbias = dbias and dbias.buffer.data or nil,
        rows = plan.rows, width = plan.width, epsilon = plan.epsilon,
    }})
    compiler.enqueue("sm_layer_norm_bf16_weight_backward", plan.width, args, dweight,
        dbias and { dbias, gradient, plan } or { gradient, plan })
end

return layer_norm
