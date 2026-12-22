-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local batch = require("snowmoon.jit.batch_rules")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local trace = require("snowmoon.jit.trace")

local function axis_spec(value, name)
    if value == nil then return 1 end
    if type(value) == "table" then
        layout.dense_length(value, name, function(axis) return axis == false end)
        local axes = {}
        for i, axis in ipairs(value) do axes[i] = axis_spec(axis, name) end
        return axes
    end
    assert(value == false or (type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0),
        name .. " expects a positive 1-based axis or false")
    return value
end

local function move_axis(value, from, to)
    if from == to then return value end
    local axes = {}
    for axis = 1, #value:shape() do axes[axis] = axis end
    table.insert(axes, to, table.remove(axes, from))
    return value:permute(axes)
end

local function check_arity(axes, count, name)
    if type(axes) == "table" then
        assert(#axes == count, name .. " expects one axis per " .. (name == "in_axes" and "input" or "output"))
    end
end

local function get_axis(axes, index)
    if type(axes) == "table" then return axes[index] end
    return axes
end

local function prepare(in_axes, size, count, ...)
    local args, slots, logical, physical, mapped = { ... }, {}, {}, {}, {}
    for i = 1, count do
        local value, axis = args[i], get_axis(in_axes, i)
        local state = tensor.state(value)
        assert(axis == false or state, "sm.vmap expects tensor inputs at mapped positions")
        if state then
            local shape, strides = value:shape(), value:strides()
            local elements = state.count
            if axis ~= false then
                layout.index(axis, #shape, "sm.vmap input axis")
                local extent = table.remove(shape, axis)
                assert(size == nil or size == extent, "sm.vmap mapped axis sizes must match")
                size = extent
                table.remove(strides, axis)
                local _, count_per_example = layout.contiguous(shape)
                elements = count_per_example
                value = move_axis(value, axis, 1)
            end
            local slot = #logical + 1
            slots[i], mapped[slot], physical[slot] = slot, axis ~= false, value
            logical[slot] = tensor.symbolic(shape, state.buffer.device, state.buffer.dtype, strides, elements)
        end
    end
    assert(size ~= nil, "sm.vmap requires at least one mapped input or axis_size")
    return size, logical, physical, mapped, args, slots
end

local function lower(graph, values, is_mapped, size)
    for i, value in ipairs(graph.constants) do values[-i] = value end
    for i, node in ipairs(graph.nodes) do
        local args, mapped = {}, {}
        for slot = 1, node.count do
            local ref = node.refs[slot]
            args[slot] = ref and values[ref] or node.args[slot]
            if ref and is_mapped[ref] then mapped[slot] = true end
        end
        local result, batched = batch.apply(node, args, mapped, size)
        local shape = result:shape()
        if batched then
            assert(table.remove(shape, 1) == size, "sm.vmap batching rule changed the batch size for " .. node.name)
        end
        assert(layout.same_shape(shape, node.shape) and result:dtype() == node.dtype and result:device() == node.device,
            "sm.vmap batching rule changed the logical result for " .. node.name)
        values[graph.inputs + i], is_mapped[graph.inputs + i] = result, batched
    end
end

return function(fn, options)
    assert(type(fn) == "function", "sm.vmap expects a function")
    assert(options == nil or type(options) == "table", "sm.vmap expects an options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "in_axes" or key == "out_axes" or key == "axis_size", "unknown sm.vmap option: " .. tostring(key))
    end
    local in_axes = axis_spec(options.in_axes, "in_axes")
    local out_axes = axis_spec(options.out_axes, "out_axes")
    local axis_size = options.axis_size
    assert(axis_size == nil or (type(axis_size) == "number" and axis_size >= 0 and axis_size < 2^53 and axis_size % 1 == 0),
        "sm.vmap axis_size must be a non-negative integer")

    return function(...)
        replay.reject("calling sm.vmap")
        assert(precision.get("autocast") == "float32", "BF16 autocast is currently eager-only")
        local count = select("#", ...)
        check_arity(in_axes, count, "in_axes")
        local size, logical, physical, mapped, args, slots = prepare(in_axes, axis_size, count, ...)
        local graph = trace(function(...)
            local proxies = { ... }
            for i, slot in pairs(slots) do args[i] = proxies[slot] end
            return fn(unpack(args, 1, count))
        end, logical, true, "sm.vmap")

        check_arity(out_axes, #graph.outputs, "out_axes")
        lower(graph, physical, mapped, size)
        local outputs = {}
        for i, slot in ipairs(graph.outputs) do
            local value, axis = physical[slot], get_axis(out_axes, i)
            if axis == false then
                assert(not mapped[slot], "sm.vmap out_axes=false requires an unmapped output")
            else
                if not mapped[slot] then value = batch.lift(value, size) end
                layout.index(axis, #value:shape(), "sm.vmap output axis")
                value = move_axis(value, 1, axis)
            end
            outputs[i] = value
        end
        return unpack(outputs)
    end
end
