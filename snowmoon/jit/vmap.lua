-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local batch = require("snowmoon.jit.batch_rules")
local concatenate = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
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

    local function pack(...)
        return { count = select("#", ...), ... }
    end

    -- Autograd transforms cannot be traced into the symbolic batch graph (the
    -- backward pass needs concrete values). Run those callbacks per example so
    -- vmap(grad)/vmap(value_and_grad) compose semantically; supported tensor
    -- kernels still use the traced batched path above.
    local function run_autograd_fallback(args, physical, mapped, slots, size)
        assert(size > 0, "sm.vmap autograd fallback requires a positive mapped axis")
        local collected, output_count = {}, nil
        for example = 1, size do
            local example_args = {}
            for index = 1, #args do
                local slot = slots[index]
                if slot and mapped[slot] then
                    example_args[index] = physical[slot]:select(1, example)
                else
                    example_args[index] = args[index]
                end
            end
            local results = pack(fn(unpack(example_args, 1, #args)))
            if output_count == nil then
                assert(results.count > 0, "sm.vmap functions must return tensors")
                output_count = results.count
            else
                assert(results.count == output_count, "sm.vmap function returned a different number of values")
            end
            for output = 1, output_count do
                local value = results[output]
                assert(tensor.state(value), "captured functions must return captured tensors")
                collected[output] = collected[output] or {}
                collected[output][example] = value
            end
        end
        check_arity(out_axes, output_count, "out_axes")
        local outputs = {}
        for output = 1, output_count do
            local axis = get_axis(out_axes, output)
            if axis == false then
                local first = collected[output][1]
                for example = 2, size do
                    local value = collected[output][example]
                    local first_state, value_state = tensor.state(first), tensor.state(value)
                    local same = layout.same_shape(first_state.shape, value_state.shape)
                        and first_state.buffer.dtype == value_state.buffer.dtype
                        and first_state.buffer.device == value_state.buffer.device
                    if same and first_state.count > 0 then
                        same = tape.no_grad(function()
                            return first:eq(value):all():get()
                        end)
                    end
                    assert(same, "sm.vmap out_axes=false requires an unmapped output")
                end
                outputs[output] = first
            else
                local value = concatenate.stack(collected[output], 1)
                layout.index(axis, #value:shape(), "sm.vmap output axis")
                outputs[output] = move_axis(value, 1, axis)
            end
        end
        return unpack(outputs, 1, output_count)
    end

    return function(...)
        replay.reject("calling sm.vmap")
        assert(precision.get("autocast") == "float32", "BF16 autocast is currently eager-only")
        local count = select("#", ...)
        check_arity(in_axes, count, "in_axes")
        local size, logical, physical, mapped, args, slots = prepare(in_axes, axis_size, count, ...)
        local ok, graph_or_error = pcall(trace, function(...)
            local proxies = { ... }
            local trace_args = {}
            for index = 1, count do trace_args[index] = args[index] end
            for i, slot in pairs(slots) do trace_args[i] = proxies[slot] end
            return fn(unpack(trace_args, 1, count))
        end, logical, true, "sm.vmap")
        if not ok then
            local message = tostring(graph_or_error)
            local fallback = message:find("changing the autograd scope is unavailable inside sm.vmap", 1, true)
                or message:find("custom_gradient is unavailable inside sm.vmap", 1, true)
                or message:find("calling sm.jit is unavailable inside sm.vmap", 1, true)
                or message:find("is unavailable inside sm.vmap: custom operator", 1, true)
                or message:find("remat is unavailable inside sm.vmap", 1, true)
                or message:find("setting the remat policy is unavailable inside sm.vmap", 1, true)
                or message:find("linalg.matrix_exp is unavailable inside sm.vmap", 1, true)
                or message:find("jvp is unavailable inside sm.vmap", 1, true)
                or message:find("sampling random tensors is unavailable inside sm.vmap", 1, true)
                or message:find("keyed dropout is unavailable inside sm.vmap", 1, true)
                or message:find("CTC loss with dynamic targets is unavailable inside sm.vmap", 1, true)
            if fallback then
                return run_autograd_fallback(args, physical, mapped, slots, size)
            end
            error(graph_or_error, 0)
        end
        local graph = graph_or_error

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
