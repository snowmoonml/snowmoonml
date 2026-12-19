local cpu = require("snowmoon.backend.cpu.reductions")
local cuda = require("snowmoon.backend.cuda.reductions")
local dtype = require("snowmoon.core.dtype")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")

local function shape(inputs, axis, keepdim)
    return reduction(inputs[1], axis, keepdim)
end

registry.define{
    name = "sum", arity = 1, parameters = 2, shape = shape, forward = { cpu = cpu.sum, cuda = cuda.sum },
    backward = function(g, node)
        return gradients.reduced_shape(g, node.plan):expand(node.arguments[1]:shape())
    end,
}
registry.define{
    name = "max", arity = 1, parameters = 2, forward = { cpu = cpu.max, cuda = cuda.max },
    save_inputs = { 1 }, save_output = true,
    shape = function(...)
        local plan = shape(...)
        assert(plan.reduction_count > 0, "max requires a non-empty reduction dimension")
        return plan
    end,
    backward = function(g, node, output)
        local plan = node.plan
        local mask = registry.call("eq", node.arguments[1], gradients.reduced_shape(output, plan))
        return mask * gradients.reduced_shape(g, plan) / mask:sum(plan.axis, true)
    end,
}
registry.define{
    name = "mean", arity = 1, parameters = 3, integer = true, bfloat16 = true,
    forward = { cpu = cpu.mean, cuda = cuda.mean },
    shape = function(inputs, axis, keepdim, output_type)
        local input_type = inputs[1].buffer.dtype
        assert(output_type ~= nil or not dtype.is_integer(input_type),
            "mean requires a floating-point input or an explicit floating-point dtype")
        output_type = output_type == nil and input_type or output_type
        assert(output_type == "float32" or output_type == "bfloat16", "mean output dtype must be float32 or bfloat16")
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
    bfloat16 = true, mixed_dtypes = true, forward = statistics,
    shape = function(inputs, axis, keepdim, correction, standard_deviation)
        local plan = statistics_plan(inputs, axis, keepdim, correction, standard_deviation)
        local input_shape = inputs[1].shape
        local strides = layout.contiguous(input_shape)
        plan.inner = axis and strides[axis] or 1
        plan.slices = inputs[2].count
        plan.shape, plan.dtype = input_shape, "float32"
        return plan
    end,
}

local function define_statistic(name, standard_deviation)
    registry.define{
        name = name, arity = 1, parameters = 3, bfloat16 = true,
        forward = statistics, save_inputs = { 1 },
        shape = function(inputs, axis, keepdim, correction)
            local plan = statistics_plan(inputs, axis, keepdim, correction, standard_deviation)
            plan.correction = correction
            return plan
        end,
        backward = function(g, node)
            local plan = node.plan
            return registry.call("statistics_gradient", node.arguments[1], gradients.reshape(g, { g:numel() }),
                plan.axis, plan.keepdim, plan.correction, standard_deviation)
        end,
    }
end

define_statistic("var", false)
define_statistic("std", true)

registry.define{
    name = "argmax", arity = 1, parameters = 3, integer = true, bfloat16 = true,
    forward = { cpu = cpu.argmax, cuda = cuda.argmax },
    shape = function(inputs, axis, keepdim, dtype)
        local plan = shape(inputs, axis, keepdim)
        assert(plan.reduction_count > 0, "argmax requires a non-empty reduction dimension")
        dtype = dtype == nil and "int64" or dtype
        assert(dtype == "int64" or dtype == "int32", "argmax output dtype must be int32 or int64")
        assert(dtype ~= "int32" or plan.reduction_count < 2^31, "argmax index may exceed int32; use int64")
        plan.dtype = dtype
        return plan
    end,
}
registry.define{
    name = "mul_sum_gradient", arity = 2, parameters = 3, internal = true,
    shape = function(_, axis, target, operand_strides)
        return { shape = target, axis = axis, operand_strides = operand_strides }
    end,
    forward = { cuda = cuda.mul_sum },
}
