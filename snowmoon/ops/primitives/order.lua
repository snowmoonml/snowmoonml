-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.order")
local cuda = require("snowmoon.backend.cuda.order")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

local function forward(backend)
    return function(output, plan, inputs)
        backend(output, plan, inputs)
        if output.count > 0 then storage.record_index_bounds(output.buffer, 1, plan.width) end
    end
end

registry.define{
    name = "order_indices", arity = 1, parameters = 4, internal = true,
    jvp = false,
    bfloat16 = true, float64 = true, integer = true, boolean = true,
    shape = function(inputs, axis, count, descending, dtype)
        local input = inputs[1]
        layout.index(axis, #input.shape, "selection axis")
        local width = input.shape[axis]
        assert(type(count) == "number" and count >= 0 and count <= width and count % 1 == 0,
            "k must be an integer between zero and the selected axis length")
        assert(dtype == "int64" or dtype == "int32", "selection index dtype must be int32 or int64")
        assert(dtype ~= "int32" or count == 0 or width < 2^31, "selection index may exceed int32; use int64")
        local shape, outer_shape, outer_strides = layout.copy(input.shape), {}, {}
        for dimension, extent in ipairs(input.shape) do
            if dimension ~= axis then
                outer_shape[#outer_shape + 1] = extent
                outer_strides[#outer_strides + 1] = input.strides[dimension]
            end
        end
        shape[axis] = count
        local strides = layout.contiguous(shape)
        return { shape = shape, dtype = dtype, descending = descending, width = width, selected = count,
            rows = width > 0 and input.count / width or 0, outer_shape = outer_shape, outer_strides = outer_strides,
            input_stride = input.strides[axis], output_stride = strides[axis] }
    end,
    forward = { cpu = forward(cpu), cuda = forward(cuda) },
}

local function select_indices(value, count, axis, options, topk)
    if type(axis) == "table" and options == nil then axis, options = nil, axis end
    assert(options == nil or type(options) == "table", "expected a selection options table")
    options = options or {}
    local direction = topk and "largest" or "descending"
    for name in pairs(options) do
        assert(name == "dtype" or name == direction, "unknown selection option: " .. tostring(name))
    end
    local descending = options[direction]
    assert(descending == nil or type(descending) == "boolean", direction .. " must be a boolean")
    if descending == nil then descending = topk end
    local input = assert(tensor.state(value), "selection expects a tensor")
    if axis == nil then axis = #input.shape end
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = #input.shape + axis + 1
    end
    layout.index(axis, #input.shape, "selection axis")
    if not topk then count = input.shape[axis] end
    local dtype = options.dtype == nil and "int64" or options.dtype
    return registry.call("order_indices", value, axis, count, descending, dtype), axis
end

local order = {}

function order.top_indices(value, k, axis, options)
    return (select_indices(value, k, axis, options, true))
end

function order.topk(value, k, axis, options)
    local ids, dimension = select_indices(value, k, axis, options, true)
    return registry.call("gather", value, ids, dimension), ids
end

function order.sort(value, axis, options)
    local ids, dimension = select_indices(value, nil, axis, options, false)
    return registry.call("gather", value, ids, dimension), ids
end

function order.argsort(value, axis, options)
    return (select_indices(value, nil, axis, options, false))
end

return order
