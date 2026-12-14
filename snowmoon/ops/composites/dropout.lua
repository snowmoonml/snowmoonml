local cpu = require("snowmoon.backend.cpu.dropout")
local cuda = require("snowmoon.backend.cuda.dropout")
local plan = require("snowmoon.ops.dropout_plan")
local registry = require("snowmoon.ops.registry")

registry.define{
    name = "dropout", arity = 1, parameters = 2, internal = true,
    shape = function(inputs, probability, seed)
        return plan(inputs[1].shape, probability, seed)
    end,
    forward = { cpu = cpu, cuda = cuda },
    backward = function(g, node)
        return registry.call("dropout", g, node.plan.probability, node.plan.seed)
    end,
}

return function(input, probability, seed)
    return registry.call("dropout", input, probability, seed)
end
