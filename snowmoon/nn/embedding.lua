local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local op = require("snowmoon.ops.registry").call
local random = require("snowmoon.core.random")

local function forward(self, indices)
    if self.zero_padding then return op("embedding_lookup", self.weight, indices, true) end
    return op("embedding_lookup", self.weight, indices)
end

return function(classes, width, seed, device, options)
    assert(type(classes) == "number" and classes >= 1 and classes <= 2^24 and classes % 1 == 0,
        "Embedding class count must be a positive float32-exact integer")
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "Embedding width must be a positive integer")
    local zero_padding
    if options ~= nil then
        assert(type(options) == "table", "Embedding options must be a table")
        for name in pairs(options) do assert(name == "padding_index", "unknown Embedding option: " .. tostring(name)) end
        assert(options.padding_index == nil or options.padding_index == 0, "Embedding padding_index must be 0")
        zero_padding = options.padding_index == 0
    end
    local size = classes * width
    assert(size < 2^51, "Embedding weights exceed the tensor allocation range")
    local draw = seed == nil and math.random or random(seed)
    local values, bound = {}, math.sqrt(3 / width)
    for index = 1, size do
        values[index] = (2 * draw() - 1) * bound
    end
    local weight = parameter(values, { classes, width }, device)
    local layer = Module(forward, { weight })
    layer.weight, layer.zero_padding = weight, zero_padding
    return layer
end
