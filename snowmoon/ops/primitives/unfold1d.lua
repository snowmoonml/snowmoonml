-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.unfold1d")
local cuda = require("snowmoon.backend.cuda.elementwise")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, width, step, padding, dilation)
    local input = inputs[1]
    assert(#input.shape == 3, "unfold1d expects [batch, time, channels]")
    width = layout.index(width, 2^51, "window width")
    step = layout.index(step or 1, 2^51, "window stride")
    dilation = layout.index(dilation or 1, 2^51, "window dilation")
    padding = padding or 0
    assert(type(padding) == "number" and padding >= 0 and padding < 2^51 and padding % 1 == 0,
        "window padding must be a non-negative integer")
    local batch, time, channels = unpack(input.shape)
    local padded_time = time + 2 * padding
    local span = (width - 1) * dilation + 1
    assert(span < 2^53, "dilated window exceeds exact integer range")
    local windows = math.max(0, 1 + math.floor((padded_time - span) / step))
    return { shape = { batch, windows, width, channels }, step = step, padding = padding, dilation = dilation,
        padded_shape = { batch, padded_time, channels } }
end

local function forward(identity, scatter)
    return function(output, plan, inputs)
        if output.count == 0 then return end
        local source = inputs[1]
        if plan.padding > 0 then
            local buffer = source.buffer
            local padded = tensor.empty(plan.padded_shape, buffer.device, buffer.dtype)
            local target = tensor.state(padded)
            identity(target, { shape = target.shape, input_strides = { { 0, 0, 0 } } }, { { scalar = 0 } })
            if source.count > 0 then
                local packed = tensor.empty(source.shape, buffer.device, buffer.dtype)
                local contiguous = tensor.state(packed)
                identity(contiguous, { shape = source.shape, input_strides = { source.strides } }, inputs)
                scatter({ shape = source.shape, strides = target.strides, buffer = target.buffer,
                    offset = plan.padding * target.strides[2] }, contiguous)
            end
            source = target
        end
        local batch, time, channel = unpack(source.strides)
        local strides = { batch, time * plan.step, time * plan.dilation, channel }
        identity(output, { shape = plan.shape, input_strides = { strides } }, { source })
    end
end

local function backward(g, node)
    local plan = node.plan
    local input = node.arguments[1]
    local result = tensor.full_like(input, 0)
    local time, windows = input:shape()[2], plan.shape[2]
    if result:numel() == 0 or windows == 0 then return result end
    for tap = 1, plan.shape[3] do
        local origin = (tap - 1) * plan.dilation + 1 - plan.padding
        local first = math.max(0, math.ceil((1 - origin) / plan.step))
        local last = math.min(windows - 1, math.floor((time - origin) / plan.step))
        if first <= last then
            result:slice(2, origin + first * plan.step, origin + last * plan.step, plan.step)
                :add_(g:select(3, tap):slice(2, first + 1, last + 1))
        end
    end
    return result
end

local function higher_order(g, node)
    local plan = node.plan
    local input = node.arguments[1]
    local batch, time, channels = unpack(input:shape())
    local windows, width = plan.shape[2], plan.shape[3]
    local result = tensor.full_like(input, 0)
    if result:numel() == 0 or windows == 0 then return result end
    local format = g:dtype()
    local working = format == "bfloat16" and result:cast("float32") or result
    for tap = 1, width do
        local origin = (tap - 1) * plan.dilation + 1 - plan.padding
        local first = math.max(0, math.ceil((1 - origin) / plan.step))
        local last = math.min(windows - 1, math.floor((time - origin) / plan.step))
        if first <= last then
            local count = last - first + 1
            local values = g:select(3, tap):slice(2, first + 1, last + 1)
            local destinations = {}
            for _ = 1, batch do
                for window = first, last do
                    local position = origin + window * plan.step
                    for _ = 1, channels do destinations[#destinations + 1] = position end
                end
            end
            local indices = tensor.new_indices(destinations, { batch, count, channels },
                { dtype = "int64", device = input:device() })
            if format == "bfloat16" then values = values:cast("float32") end
            working = registry.call("scatter_add", working, indices, values, 2)
        end
    end
    return format == "bfloat16" and working:cast("bfloat16") or working
end

registry.define{
    name = "unfold1d", arity = 1, parameters = 4, shape = shape, backward = backward, higher_order = higher_order, float64 = true,
    jvp = function(d, _, _, _, ...) return registry.call("unfold1d", d[1], ...) end,
    forward = { cpu = cpu, cuda = forward(cuda.operation("identity"), cuda.copy) },
}
