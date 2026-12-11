local cpu = require("snowmoon.backend.cpu.dropout")
local cuda = require("snowmoon.backend.cuda.dropout")
local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")

registry.define{
    name = "dropout", arity = 1, parameters = 2, internal = true,
    shape = function(inputs, probability, seed)
        assert(type(probability) == "number" and probability >= 0 and probability < 1,
            "dropout probability must be in [0, 1)")
        assert(type(seed) == "number" and seed >= 0 and seed < 2^32 and seed % 1 == 0,
            "dropout seed must be an unsigned 32-bit integer")
        return { shape = inputs[1].shape, threshold = math.floor(probability * 2^32),
            seed = seed, scale = dtype.scalar(1 / (1 - probability)), probability = probability }
    end,
    forward = { cpu = cpu, cuda = cuda },
    backward = function(g, node)
        return registry.call("dropout", g, node.plan.probability, node.plan.seed)
    end,
}

return function(input, probability, seed)
    return registry.call("dropout", input, probability, seed)
end
