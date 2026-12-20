local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local binding = require("snowmoon.nn.parameter_binding")
local op = require("snowmoon.ops.registry").call
local random = require("snowmoon.core.random")
local fields = { seed = true, device = true, padding_index = true, weight = true }

local function forward(self, indices)
    if self.zero_padding then return op("embedding_lookup", self.weight, indices, true) end
    return op("embedding_lookup", self.weight, indices)
end

return function(classes, width, seed, device, options)
    assert(type(classes) == "number" and classes >= 1 and classes % 1 == 0,
        "Embedding class count must be a positive integer")
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "Embedding width must be a positive integer")
    local weight, zero_padding
    local shape = { classes, width }
    if type(seed) == "table" then
        assert(device == nil and options == nil, "Embedding options cannot be combined with positional arguments")
        options = seed
        binding.options(options, fields, "Embedding")
        device, seed = binding.device(options.device, options.weight), options.seed
        if options.weight ~= nil then weight = binding.tensor(options.weight, shape, device, "float32", "Embedding weight") end
    elseif options ~= nil then
        binding.options(options, { padding_index = true }, "Embedding")
    end
    if options ~= nil then
        assert(options.padding_index == nil or options.padding_index == 0, "Embedding padding_index must be 0")
        zero_padding = options.padding_index == 0
    end
    local size = classes * width
    assert(size < 2^51, "Embedding weights exceed the tensor allocation range")
    if not weight then
        local draw = seed == nil and math.random or random(seed)
        local values, bound = {}, math.sqrt(3 / width)
        for index = 1, size do values[index] = (2 * draw() - 1) * bound end
        weight = parameter(values, shape, device)
    end
    local layer = Module(forward):register_parameter("weight", weight)
    layer.zero_padding = zero_padding
    return layer
end
