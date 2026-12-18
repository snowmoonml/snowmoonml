local cpu = require("snowmoon.backend.cpu.cast")
local cuda = require("snowmoon.backend.cuda.cast")
local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")

registry.define{
    name = "cast", arity = 1, parameters = 1, bfloat16 = true,
    shape = function(inputs, target)
        assert(target ~= nil, "cast requires a dtype")
        assert(not dtype.is_integer(target), "cast does not support integer tensors")
        return { shape = inputs[1].shape, dtype = dtype.resolve(target).name }
    end,
    forward = { cpu = cpu, cuda = cuda.forward },
    -- Casts use a straight-through gradient, in float32.
    backward = function(g) return g end,
}
