-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.reductions")
local cuda = require("snowmoon.backend.cuda.reductions")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local dtype = require("snowmoon.core.dtype")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, axis, keepdim)
    return reduction(inputs[1], axis, keepdim)
end

registry.define{
    name = "sum", arity = 1, float64 = true, parameters = 2, shape = shape,
    forward = { cpu = cpu.sum, cuda = cuda.sum, metal = metal.reduction(0), rocm = rocm.reduction(0) }, higher_order = true,
    jvp = function(d, _, plan) return d[1]:sum(plan.axes or plan.axis, plan.keepdim) end,
    backward = function(g, node)
        return gradients.reduced_shape(g, node.plan):expand(node.arguments[1]:shape())
    end,
}
local function define_extreme(name, minimum, indices)
    local forward = { cpu = cpu.extreme, cuda = cuda.extreme }
    if name == "max" then forward = { cpu = cpu.max, cuda = cuda.max } end
    forward.metal = metal.reduction(minimum and 3 or 2)
    forward.rocm = rocm.reduction(minimum and 3 or 2)
    local function directional(d, output, plan, input)
        if plan.axes and #plan.axes == 0 then return d[1] end
        local mask = registry.call("eq", input, gradients.reduced_shape(output, plan))
        local axis = plan.axes or plan.axis
        return registry.call("where", mask, d[1], 0):sum(axis, plan.keepdim) / mask:sum(axis, plan.keepdim)
    end
    registry.define{
        name = name, arity = 1, parameters = indices and 3 or 2, integer = true, bfloat16 = true, float64 = true,
        forward = forward, save_inputs = not indices and { 1 } or nil, save_output = not indices, higher_order = not indices,
        jvp = not indices and directional,
        shape = function(inputs, axis, keepdim, output_type)
            assert(not indices or type(axis) ~= "table", name .. " expects one axis or nil")
            local plan = shape(inputs, axis, keepdim)
            assert(plan.reduction_count > 0, name .. " requires a non-empty reduction dimension")
            plan.minimum, plan.indices = minimum, indices
            if indices then
                output_type = output_type == nil and "int64" or output_type
                assert(output_type == "int64" or output_type == "int32", name .. " output dtype must be int32 or int64")
                assert(output_type ~= "int32" or plan.reduction_count < 2^31, name .. " index may exceed int32; use int64")
                plan.dtype = output_type
            end
            return plan
        end,
        backward = not indices and function(g, node, output)
            local plan, input = node.plan, node.arguments[1]
            if plan.axes and #plan.axes == 0 then return g end
            if input:dtype() == "bfloat16" then
                input, output = input:cast("float32"), output:cast("float32")
            end
            local mask = registry.call("eq", input, gradients.reduced_shape(output, plan))
            return mask * gradients.reduced_shape(g, plan) / mask:sum(plan.axes or plan.axis, true)
        end or nil,
    }
end

define_extreme("max", false, false)
define_extreme("min", true, false)
define_extreme("argmax", false, true)
define_extreme("argmin", true, true)
registry.define{
    name = "mean", arity = 1, float64 = true, parameters = 3, integer = true, bfloat16 = true, higher_order = true,
    jvp = function(d, output, plan) return d[1]:mean(plan.axes or plan.axis, plan.keepdim, output:dtype()) end,
    forward = { cpu = cpu.mean, cuda = cuda.mean, metal = metal.reduction(1), rocm = rocm.reduction(1) },
    shape = function(inputs, axis, keepdim, output_type)
        local input_type = inputs[1].buffer.dtype
        assert(output_type ~= nil or not dtype.is_integer(input_type),
            "mean requires a floating-point input or an explicit floating-point dtype")
        if output_type == nil then
            local autocast = input_type == "bfloat16" and inputs[1].buffer.device == "cuda" and precision.get("autocast") == "bfloat16"
            output_type = autocast and "float32" or input_type
        end
        assert(dtype.is_floating(output_type), "mean output dtype must be floating-point")
        local plan = shape(inputs, axis, keepdim)
        plan.dtype = output_type
        return plan
    end,
    backward = function(g, node)
        local plan = node.plan
        local scaled = g / math.max(plan.reduction_count, 1)
        return gradients.reduced_shape(scaled, plan):expand(node.arguments[1]:shape())
    end,
}

local function statistics_plan(inputs, axis, keepdim, correction, standard_deviation)
    correction = correction == nil and 0 or correction
    assert(type(correction) == "number" and correction > -math.huge and correction < math.huge,
        "correction must be a finite number")
    local plan = shape(inputs, axis, keepdim)
    plan.slice_shape = plan.shape
    plan.divisor = plan.reduction_count - correction
    plan.standard_deviation = standard_deviation
    return plan
end

local statistics = { cpu = cpu.statistics, cuda = cuda.statistics }
registry.define{
    name = "statistics_gradient", arity = 2, parameters = 4, internal = true,
    bfloat16 = true, float64 = true, mixed_dtypes = true, forward = statistics,
    shape = function(inputs, axis, keepdim, correction, standard_deviation)
        local plan = statistics_plan(inputs, axis, keepdim, correction, standard_deviation)
        local input_shape = inputs[1].shape
        local strides = layout.contiguous(input_shape)
        plan.inner = plan.axis and strides[plan.axis] or 1
        plan.slices = inputs[2].count
        plan.shape, plan.dtype = input_shape, dtype.gradient(inputs[1].buffer.dtype)
        return plan
    end,
}

local function statistic_backward(g, node, standard_deviation)
    local plan, input = node.plan, node.arguments[1]
    local seeds = gradients.reshape(g, { g:numel() })
    if not plan.axes or #plan.axes == 0 then
        return registry.call("statistics_gradient", input, seeds, plan.axes or plan.axis, plan.keepdim,
            plan.correction, standard_deviation)
    end

    -- Keep each gradient slice contiguous by putting its reduced axes last.
    local order, inverse, reduced = {}, {}, {}
    local rank, next_reduced = #input:shape(), 1
    for dimension = 1, rank do
        if dimension == plan.axes[next_reduced] then
            next_reduced = next_reduced + 1
        else
            order[#order + 1] = dimension
        end
    end
    for _, dimension in ipairs(plan.axes) do
        order[#order + 1] = dimension
        reduced[#reduced + 1] = #order
    end
    for dimension, original in ipairs(order) do inverse[original] = dimension end
    return registry.call("statistics_gradient", input:permute(order), seeds, reduced, false,
        plan.correction, standard_deviation):permute(inverse)
end

local function statistic_higher_order(g, node, standard_deviation)
    local plan, input = node.plan, node.arguments[1]
    local axis = plan.axes or plan.axis
    if plan.reduction_count == 0 or plan.divisor <= 0 then
        return tensor.full_like(input, 0 / 0)
    end
    local centered = input - input:mean(axis, true)
    local projected = gradients.reduced_shape(g, plan)
    if standard_deviation then
        local variance = (centered * centered):sum(axis, true) / plan.divisor
        local zero = variance:eq(0)
        local deviation = (variance + zero):sqrt()
        local partial = centered * projected / plan.divisor
        return registry.call("where", zero, 0, partial / deviation)
    end
    return 2 * centered * projected / plan.divisor
end

local function define_statistic(name, standard_deviation)
    registry.define{
        name = name, arity = 1, parameters = 3, bfloat16 = true, float64 = true, autocast_float32 = true,
        forward = statistics, save_inputs = { 1 },
        jvp = function(d, output, plan, input)
            if plan.reduction_count == 0 or plan.divisor <= 0 then
                return tensor.full_like(output, 0 / 0)
            end
            local axis = plan.axes or plan.axis
            local centered = input - input:mean(axis, true)
            local partial = (centered * d[1]):sum(axis, plan.keepdim) / plan.divisor
            if standard_deviation then
                local zero = output:eq(0)
                return registry.call("where", zero, 0, partial / registry.call("where", zero, 1, output))
            end
            return 2 * partial
        end,
        shape = function(inputs, axis, keepdim, correction)
            local plan = statistics_plan(inputs, axis, keepdim, correction, standard_deviation)
            plan.correction = correction
            return plan
        end,
        backward = function(g, node)
            return statistic_backward(g, node, standard_deviation)
        end,
        higher_order = function(g, node)
            return statistic_higher_order(g, node, standard_deviation)
        end,
    }
end

define_statistic("var", false)
define_statistic("std", true)

registry.define{
    name = "cumsum", arity = 1, parameters = 3, internal = true, bfloat16 = true, float64 = true, integer = true, higher_order = true,
    jvp = function(d, output, plan) return registry.call("cumsum", d[1], plan.axis, plan.reverse, output:dtype()) end,
    shape = function(inputs, axis, reverse, output_type)
        local input = inputs[1]
        local plan = reduction(input, axis)
        local strides = layout.contiguous(input.shape)
        plan.slice_shape, plan.shape = plan.shape, input.shape
        plan.slices = plan.reduction_count == 0 and 0 or input.count / plan.reduction_count
        plan.inner, plan.reverse = strides[plan.axis], reverse
        plan.dtype = output_type
        return plan
    end,
    forward = { cpu = cpu.cumsum, cuda = cuda.cumsum },
    backward = function(g, node)
        return registry.call("cumsum", g, node.plan.axis, not node.plan.reverse)
    end,
}

registry.define{
    name = "mul_sum_gradient", arity = 2, parameters = 3, internal = true,
    shape = function(_, axis, target, operand_strides)
        return { shape = target, axis = axis, operand_strides = operand_strides }
    end,
    forward = { cuda = cuda.mul_sum },
}

return function(value, axis, output_type)
    local input = assert(tensor.state(value), "cumsum expects a tensor")
    if axis == nil and #input.shape == 1 then axis = 1 end
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = #input.shape + axis + 1
    end
    layout.index(axis, #input.shape, "cumsum axis")
    local kind = input.buffer.dtype
    assert(kind ~= "bool", "cumsum expects a numeric tensor")
    if output_type == nil then output_type = kind == "int32" and "int64" or kind end
    assert(dtype.is_floating(output_type) or dtype.is_integer(output_type), "cumsum output dtype must be numeric")
    if kind == "int32" and output_type == "int64" then
        return registry.call("cumsum", value, axis, false, output_type)
    end
    if kind ~= output_type then
        if dtype.is_integer(kind) or dtype.is_integer(output_type) then
            value = registry.call("concat", value, axis, output_type, true)
        else
            value = value:cast(output_type)
        end
    end
    return registry.call("cumsum", value, axis, false)
end
