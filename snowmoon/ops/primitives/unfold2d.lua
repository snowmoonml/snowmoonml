-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.cast")
local cpu_fold = require("snowmoon.backend.cpu.fold2d")
local cuda_fold = require("snowmoon.backend.cuda.fold2d")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)
    local batch, height, width, channels = unpack(inputs[1].shape)
    dilation_h, dilation_w = dilation_h or 1, dilation_w or 1
    local span_h, span_w = (kernel_h - 1) * dilation_h + 1, (kernel_w - 1) * dilation_w + 1
    assert(span_h < 2^53 and span_w < 2^53, "dilated window exceeds exact integer range")
    local padded_h, padded_w = height + 2 * pad_h, width + 2 * pad_w
    local out_h = math.max(0, 1 + math.floor((padded_h - span_h) / stride_h))
    local out_w = math.max(0, 1 + math.floor((padded_w - span_w) / stride_w))
    return {
        shape = { batch, out_h, out_w, kernel_h, kernel_w, channels },
        padded_shape = { batch, padded_h, padded_w, channels },
        stride_h = stride_h, stride_w = stride_w, pad_h = pad_h, pad_w = pad_w,
        dilation_h = dilation_h, dilation_w = dilation_w,
    }
end

local function forward(pack, copy)
    return function(output, plan, inputs)
        if output.count == 0 then return end
        local source = inputs[1]
        if plan.pad_h > 0 or plan.pad_w > 0 then
            local format = source.buffer.dtype
            local bytes = dtype.resolve(format).bytes
            local padded = tensor.state(tensor.empty(plan.padded_shape, source.buffer.device, format))
            memory.zero(padded.buffer.data, padded.buffer.device, padded.count * bytes)
            if source.count > 0 then
                if not layout.is_contiguous(source) then
                    local packed = tensor.state(tensor.empty(source.shape, source.buffer.device, format))
                    pack(packed, source)
                    source = packed
                end
                copy({ shape = source.shape, strides = padded.strides, buffer = padded.buffer, count = source.count,
                    offset = plan.pad_h * padded.strides[2] + plan.pad_w * padded.strides[3] }, source)
            end
            source = padded
        end
        local batch, row, column, channel = unpack(source.strides)
        local windows = { shape = plan.shape, count = output.count, buffer = source.buffer, offset = source.offset,
            strides = { batch, row * plan.stride_h, column * plan.stride_w,
                row * plan.dilation_h, column * plan.dilation_w, channel } }
        pack(output, windows)
    end
end

registry.define{
    name = "unfold2d", arity = 1, parameters = 8, internal = true, shape = shape, higher_order = true, float64 = true,
    jvp = function(d, _, _, _, ...) return registry.call("unfold2d", d[1], ...) end,
    forward = {
        cpu = forward(function(output, source) cpu.pack(output.buffer.data, source) end, cpu.copy),
        cuda = forward(function(output, source) cuda.forward(output, nil, { source }) end, cuda.scatter),
    },
    backward = function(gradient, node)
        local plan = node.plan
        local _, height, width = unpack(node.arguments[1]:shape())
        return registry.call("fold2d", gradient, height, width, plan.stride_h, plan.stride_w,
            plan.pad_h, plan.pad_w, plan.dilation_h, plan.dilation_w)
    end,
}

registry.define{
    name = "fold2d", arity = 1, parameters = 8, internal = true, bfloat16 = true, float64 = true, higher_order = true,
    jvp = function(d, _, _, _, ...) return registry.call("fold2d", d[1], ...) end,
    shape = function(inputs, height, width, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)
        local batch, _, _, _, _, channels = unpack(inputs[1].shape)
        return {
            shape = { batch, height, width, channels },
            stride_h = stride_h, stride_w = stride_w, pad_h = pad_h, pad_w = pad_w,
            dilation_h = dilation_h, dilation_w = dilation_w,
        }
    end,
    forward = { cpu = cpu_fold, cuda = cuda_fold },
    backward = function(gradient, node)
        local plan = node.plan
        local _, in_h, in_w, kernel_h, kernel_w = unpack(node.arguments[1]:shape())
        local patches = registry.call("unfold2d", gradient, kernel_h, kernel_w, plan.stride_h, plan.stride_w,
            plan.pad_h, plan.pad_w, plan.dilation_h, plan.dilation_w)
        -- Output padding can expose additional windows when it is at least the stride.
        local _, rows, columns = unpack(patches:shape())
        if rows ~= in_h then patches = patches:slice(2, 1, in_h) end
        if columns ~= in_w then patches = patches:slice(3, 1, in_w) end
        return patches
    end,
}
