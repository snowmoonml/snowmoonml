-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu_copy = require("snowmoon.backend.cpu.concat")
local cuda_copy = require("snowmoon.backend.cuda.concat")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, widths, value)
    local input = inputs[1]
    local dimensions, starts = {}, {}
    for axis, size in ipairs(input.shape) do
        local before, after = widths[2 * axis - 1], widths[2 * axis]
        dimensions[axis], starts[axis] = size + before + after, before
    end
    local strides, count = layout.contiguous(dimensions)
    local offset = 0
    for axis, start in ipairs(starts) do offset = offset + start * strides[axis] end
    local format = dtype.resolve(input.buffer.dtype)
    return {
        shape = dimensions, starts = starts, fill = count ~= input.count,
        format = format, value = format.encode(value),
        segments = {{ offset = offset, contiguous = layout.is_contiguous(input)
            and layout.is_contiguous({ shape = input.shape, strides = strides, count = input.count }) }},
    }
end

local function fill_cuda(output, plan)
    local format, value = plan.format, plan.value
    if value == 0 and (format.integer or 1 / value > 0) then
        storage.fill(output.buffer, output.count, format, value)
        return
    end
    -- Broadcast a single device value through the typed copy kernel.
    local buffer = storage.new(1, format, "cuda")
    storage.fill(buffer, 1, format, value)
    local strides = {}
    for axis = 1, #output.shape do strides[axis] = 0 end
    cuda_copy(output, { segments = {{ offset = 0 }} }, {{ buffer = buffer, shape = output.shape,
        strides = strides, offset = 0, count = output.count }})
end

registry.define{
    name = "pad", arity = 1, parameters = 2, internal = true, boolean = true, integer = true, bfloat16 = true, float16 = true, float64 = true, higher_order = true,
    shape = shape,
    jvp = function(d, _, _, _, widths) return registry.call("pad", d[1], widths, 0) end,
    forward = {
        cpu = function(output, plan, inputs)
            if plan.fill then storage.fill(output.buffer, output.count, plan.format, plan.value) end
            cpu_copy(output, plan, inputs)
        end,
        cuda = function(output, plan, inputs)
            if plan.fill then fill_cuda(output, plan) end
            cuda_copy(output, plan, inputs)
        end,
    },
    backward = function(gradient, node)
        for axis, size in ipairs(node.arguments[1]:shape()) do
            local before = node.plan.starts[axis]
            if before > 0 or size ~= node.plan.shape[axis] then
                gradient = gradient:slice(axis, before + 1, before + size)
            end
        end
        return gradient
    end,
}

return function(input, widths, options)
    local state = assert(tensor.state(input), "pad expects an input tensor")
    assert(layout.dense_length(widths, "pad widths", function(pair) return type(pair) == "table" end) == #state.shape,
        "pad expects a {before, after} pair for each tensor axis")
    local flat = {}
    for axis, pair in ipairs(widths) do
        assert(layout.dense_length(pair, "pad width pair") == 2, "pad widths must be {before, after} pairs")
        for _, width in ipairs(pair) do
            assert(width >= 0 and width < 2^53 and width % 1 == 0, "pad widths must be non-negative integers")
            flat[#flat + 1] = width
        end
    end
    if options == nil then options = {} end
    assert(type(options) == "table", "expected pad options table")
    for key in pairs(options) do assert(key == "value", "unknown pad option: " .. tostring(key)) end
    local value = options.value
    if value == nil then value = 0 end
    local kind = state.buffer.dtype
    assert(type(value) == "number" or (kind == "bool" and type(value) == "boolean")
        or (kind == "int64" and type(value) == "cdata"), "pad value must be a scalar matching the tensor dtype")
    return registry.call("pad", input, flat, value)
end
