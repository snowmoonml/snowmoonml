-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.concat")
local cuda = require("snowmoon.backend.cuda.concat")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, axis, requested_dtype, allow_loss)
    local result_shape = layout.copy(inputs[1].shape)
    local rank = #result_shape
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
    layout.index(axis, rank, "concat axis")
    result_shape[axis] = 0
    local result_dtype = requested_dtype or inputs[1].buffer.dtype
    for _, input in ipairs(inputs) do
        assert(#input.shape == rank, "concat tensors must have the same rank")
        for dimension = 1, rank do
            assert(dimension == axis or input.shape[dimension] == result_shape[dimension],
                "concat shapes must match outside the selected axis")
        end
        result_shape[axis] = result_shape[axis] + input.shape[axis]
        if not requested_dtype then
            result_dtype = dtype.promote(result_dtype, input.buffer.dtype)
        end
    end
    local strides = layout.contiguous(result_shape)
    local integer_result = dtype.is_integer(result_dtype)
    local segments, position, checked_integer_cast = {}, 0, nil
    for slot, input in ipairs(inputs) do
        local source_dtype = input.buffer.dtype
        local safe = dtype.can_cast_safely(source_dtype, result_dtype)
        if not safe then
            assert(allow_loss, ("cannot safely cast %s to %s"):format(source_dtype, result_dtype))
            if integer_result and input.count > 0 then
                checked_integer_cast = "concat cast value out of range for " .. result_dtype
            end
        end
        segments[slot] = { offset = position * strides[axis], first = position + 1,
            last = position + input.shape[axis],
            contiguous = source_dtype == result_dtype and layout.is_contiguous(input)
                and layout.is_contiguous({ count = input.count, shape = input.shape, strides = strides }) }
        position = position + input.shape[axis]
    end
    return { shape = result_shape, dtype = result_dtype, axis = axis, segments = segments,
        checked_integer_cast = checked_integer_cast, stop_gradient = integer_result or result_dtype == "bool" }
end

registry.define{
    name = "concat", variadic = true, parameters = 3, internal = true,
    mixed_dtypes = true, integer = true, bfloat16 = true, float16 = true, float64 = true, boolean = true, shape = shape, higher_order = true,
    forward = { cpu = cpu, cuda = cuda },
    jvp = function(d, _, plan, ...)
        local count = #plan.segments
        local parts = { ... }
        for i = 1, count do parts[i] = d[i] or tensor.full_like(parts[i], 0, dtype.gradient(parts[i]:dtype())) end
        parts[count + 1], parts[count + 2], parts[count + 3] = plan.axis, plan.dtype, true
        return registry.call("concat", unpack(parts, 1, count + 3))
    end,
    backward = function(gradient, node)
        local results = {}
        for slot = 1, node.arity do
            if node.parents[slot] then
                local segment = node.plan.segments[slot]
                results[slot] = gradient:slice(node.plan.axis, segment.first, segment.last)
            end
        end
        return unpack(results, 1, node.arity)
    end,
}

local function stack_axis(input, plan)
    return tensor.alias(input, plan.shape, plan.strides, input.offset, input.count)
end

registry.define{
    name = "stack_axis", arity = 1, parameters = 1, internal = true,
    integer = true, bfloat16 = true, float16 = true, float64 = true, boolean = true, view = true, higher_order = true,
    shape = function(inputs, axis)
        local input = inputs[1]
        local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
        table.insert(shape, axis, 1)
        table.insert(strides, axis, 1)
        return { shape = shape, strides = strides, offset = input.offset, count = input.count, axis = axis }
    end,
    forward = { cpu = stack_axis, cuda = stack_axis },
    jvp = function(d, _, plan) return registry.call("stack_axis", d[1], plan.axis) end,
    backward = function(gradient, node) return gradient:select(node.plan.axis, 1) end,
}

local function tensor_count(tensors, operation)
    local count = layout.dense_length(tensors, operation .. " tensors", tensor.state)
    assert(count > 0, operation .. " expects at least one tensor")
    return count
end

local function join(arguments, count, axis, options, operation)
    assert(options == nil or type(options) == "table", operation .. " options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "dtype" or key == "casting", "unknown " .. operation .. " option: " .. tostring(key))
    end
    local casting = options.casting
    assert(casting == nil or casting == "safe" or casting == "unsafe",
        operation .. " casting must be 'safe' or 'unsafe'")
    local result_dtype
    if options.dtype ~= nil then result_dtype = dtype.resolve(options.dtype).name end
    local allow_loss = casting == "unsafe" or (casting == nil and result_dtype == nil)
    arguments[count + 1], arguments[count + 2], arguments[count + 3] = axis, result_dtype, allow_loss
    return registry.call("concat", unpack(arguments, 1, count + 3))
end

local function concat(tensors, axis, options)
    local count = tensor_count(tensors, "concat")
    return join(layout.copy(tensors), count, axis, options, "concat")
end

local function stack(tensors, axis, options)
    local count = tensor_count(tensors, "stack")
    local first = assert(tensor.state(tensors[1]), "stack expects a list of tensors")
    if type(axis) == "table" and options == nil then
        options, axis = axis, nil
    end
    axis = axis == nil and 1 or axis
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = #first.shape + 1 + axis + 1
    end
    layout.index(axis, #first.shape + 1, "stack axis")
    local arguments = {}
    for index, value in ipairs(tensors) do
        local input = assert(tensor.state(value), "stack expects a list of tensors")
        assert(layout.same_shape(input.shape, first.shape), "stack tensors must have the same shape")
        arguments[index] = registry.call("stack_axis", value, axis)
    end
    return join(arguments, count, axis, options, "stack")
end

local function vstack(tensors, options)
    local count = layout.dense_length(tensors, "vstack tensors", tensor.state)
    assert(count > 0, "vstack requires at least one tensor")
    local first = assert(tensor.state(tensors[1]), "vstack expects tensors")
    local rank = #first.shape
    assert(rank >= 1, "vstack expects tensors with at least one dimension")
    if rank == 1 then
        local rows = {}
        for index = 1, count do
            local state = assert(tensor.state(tensors[index]), "vstack expects tensors")
            assert(#state.shape == 1, "vstack tensors must share rank")
            rows[index] = tensors[index]:reshape({ 1, state.shape[1] })
        end
        return concat(rows, 1, options)
    end
    return concat(tensors, 1, options)
end
local function hstack(tensors, options)
    local count = layout.dense_length(tensors, "hstack tensors", tensor.state)
    assert(count > 0, "hstack requires at least one tensor")
    local first = assert(tensor.state(tensors[1]), "hstack expects tensors")
    local rank = #first.shape
    assert(rank >= 1, "hstack expects tensors with at least one dimension")
    for index = 2, count do
        local state = assert(tensor.state(tensors[index]), "hstack expects tensors")
        assert(#state.shape == rank, "hstack tensors must share rank")
    end
    return concat(tensors, rank == 1 and 1 or 2, options)
end
local function row_stack(tensors, options)
    return vstack(tensors, options)
end

local function column_stack(tensors, options)
    local count = layout.dense_length(tensors, "column_stack tensors", tensor.state)
    assert(count > 0, "column_stack requires at least one tensor")
    local first = assert(tensor.state(tensors[1]), "column_stack expects tensors")
    local rank = #first.shape
    assert(rank >= 1, "column_stack expects tensors with at least one dimension")
    for index = 2, count do
        local state = assert(tensor.state(tensors[index]), "column_stack expects tensors")
        assert(#state.shape == rank, "column_stack tensors must share rank")
    end
    if rank == 1 then
        local columns = {}
        for index = 1, count do
            local state = assert(tensor.state(tensors[index]), "column_stack expects tensors")
            columns[index] = tensors[index]:reshape({ state.shape[1], 1 })
        end
        return concat(columns, 2, options)
    end
    return concat(tensors, 2, options)
end

return { concat = concat, stack = stack, vstack = vstack, hstack = hstack,
    row_stack = row_stack, column_stack = column_stack }
