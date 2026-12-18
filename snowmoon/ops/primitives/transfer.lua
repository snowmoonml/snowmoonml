local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.transfer")
local device = require("snowmoon.core.device")
local registry = require("snowmoon.ops.registry")

registry.define{
    name = "to", arity = 1, parameters = 1, bfloat16 = true, integer = true,
    shape = function(inputs, target)
        assert(target ~= nil, "to requires a device")
        return { shape = inputs[1].shape, device = device.normalize(target) }
    end,
    forward = { cpu = function(output, _, inputs) cpu.pack(output.buffer.data, inputs[1]) end, cuda = cuda },
    backward = function(g, node) return g:to(node.arguments[1]:device()) end,
}
