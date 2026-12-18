local cpu = require("snowmoon.backend.cpu.reductions")
local cuda = require("snowmoon.backend.cuda.reductions")
local gradients = require("snowmoon.ops.gradients")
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
    name = "mul_sum_gradient", arity = 2, parameters = 3, internal = true,
    shape = function(_, axis, target, operand_strides)
        return { shape = target, axis = axis, operand_strides = operand_strides }
    end,
    forward = { cuda = cuda.mul_sum },
}
