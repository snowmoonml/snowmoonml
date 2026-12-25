-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local group_norm = {}

local function fields(plan)
    return {
        batch = plan.batch, groups = plan.groups, channels = plan.channels,
        channels_per_group = plan.channels_per_group, before = plan.before,
        after = plan.after, epsilon = plan.epsilon,
    }
end

function group_norm.forward(output, plan, inputs)
    local input, weight, bias = inputs[1], inputs[2], inputs[3]
    local args = fields(plan)
    args.output = output.buffer.data
    args.input = input.buffer.data + input.offset
    args.weight = weight.buffer.data + weight.offset
    args.bias = bias.buffer.data + bias.offset
    local value = ffi.new("sm_group_norm_affine[1]", { args })
    compiler.enqueue("sm_group_norm_affine_forward", plan.batch * plan.groups, value, output,
        { inputs, plan })
end

function group_norm.backward_input(output, plan, gradient, inputs)
    local input, weight = inputs[1], inputs[2]
    local args = fields(plan)
    args.input = input.buffer.data + input.offset
    args.weight = weight.buffer.data + weight.offset
    args.gradient = gradient.buffer.data + gradient.offset
    args.input_gradient = output.buffer.data
    local value = ffi.new("sm_group_norm_affine[1]", { args })
    compiler.enqueue("sm_group_norm_affine_backward_input", plan.batch * plan.groups, value, output,
        { gradient, input, weight, plan })
end

function group_norm.forward_plain(output, plan, inputs)
    local input = inputs[1]
    local args = fields(plan)
    args.output = output.buffer.data
    args.input = input.buffer.data + input.offset
    local value = ffi.new("sm_group_norm_affine[1]", { args })
    compiler.enqueue("sm_group_norm_affine_forward", plan.batch * plan.groups, value, output,
        { inputs, plan })
end

function group_norm.backward_input_plain(output, plan, gradient, inputs)
    local input = inputs[1]
    local args = fields(plan)
    args.input = input.buffer.data + input.offset
    args.gradient = gradient.buffer.data + gradient.offset
    args.input_gradient = output.buffer.data
    local value = ffi.new("sm_group_norm_affine[1]", { args })
    compiler.enqueue("sm_group_norm_affine_backward_input", plan.batch * plan.groups, value, output,
        { gradient, input, plan })
end

function group_norm.backward_weight(weight_gradient, bias_gradient, plan, gradient, inputs)
    local input = inputs[1]
    local args = fields(plan)
    args.input = input.buffer.data + input.offset
    args.gradient = gradient.buffer.data + gradient.offset
    args.weight_gradient = weight_gradient.buffer.data
    args.bias_gradient = bias_gradient.buffer.data
    local value = ffi.new("sm_group_norm_affine[1]", { args })
    compiler.enqueue("sm_group_norm_affine_backward_weight", plan.channels, value, weight_gradient,
        { bias_gradient, gradient, input, plan })
end

return group_norm
