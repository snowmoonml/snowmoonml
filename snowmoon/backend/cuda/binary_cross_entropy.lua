-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local elementwise = require("snowmoon.backend.cuda.elementwise")
local layout = require("snowmoon.core.layout")

local binary_cross_entropy = {}

local function arguments(plan, inputs, count, upstream)
    local args = ffi.new("sm_binary_cross_entropy[1]")
    local params, flat = args[0], true
    params.count = count
    for index, input in ipairs(inputs) do
        elementwise.input(params.inputs[index - 1], input)
        if input.buffer and (input.count ~= count or not layout.is_contiguous(input)) then flat = false end
    end
    if upstream then
        elementwise.input(params.inputs[4], upstream)
        flat = flat and layout.is_contiguous(upstream)
    end
    if flat then return args end

    local shape, strides = plan.shape, plan.input_strides
    local metadata
    params.rank = #shape
    local upstream_strides = upstream and upstream.strides or nil
    if params.rank <= 8 then
        compiler.pack_metadata(params.inline_metadata, shape, strides[1], strides[2], strides[3], strides[4],
            upstream_strides or {})
    elseif upstream then
        metadata = compiler.metadata(shape, strides[1], strides[2], strides[3], strides[4], upstream_strides)
    else
        metadata = compiler.metadata(shape, unpack(strides))
    end
    params.metadata = metadata
    return args, metadata
end

function binary_cross_entropy.forward(output, plan, inputs)
    if output.count == 0 then return end
    local args, metadata = arguments(plan, inputs, output.count)
    args[0].loss = output.buffer.data
    compiler.enqueue("sm_binary_cross_entropy_forward", output.count, args, output, { inputs, metadata })
end

function binary_cross_entropy.backward(plan, upstream, logits_gradient, targets_gradient)
    if upstream.count == 0 then return end
    local args, metadata = arguments(plan, plan.inputs, upstream.count, upstream)
    args[0].logits_gradient = logits_gradient and logits_gradient.buffer.data or nil
    args[0].targets_gradient = targets_gradient and targets_gradient.buffer.data or nil
    compiler.enqueue("sm_binary_cross_entropy_backward", upstream.count, args,
        { logits_gradient, targets_gradient }, { plan, upstream, metadata })
end

return binary_cross_entropy
