local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local one_hot = require("snowmoon.ops.composites.one_hot")
local random = require("snowmoon.core.random")

local function forward(self, indices)
    local selected = one_hot(indices, self._classes, "Embedding index"):matmul(self.weight)
    local shape = indices:shape()
    shape[#shape + 1] = self._width
    return selected:reshape(shape)
end

return function(classes, width, seed, device)
    assert(type(classes) == "number" and classes >= 1 and classes <= 2^24 and classes % 1 == 0,
        "Embedding class count must be a positive float32-exact integer")
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "Embedding width must be a positive integer")
    local size = classes * width
    assert(size < 2^51, "Embedding weights exceed the tensor allocation range")
    local draw = seed == nil and math.random or random(seed)
    local values, bound = {}, math.sqrt(3 / width)
    for index = 1, size do
        values[index] = (2 * draw() - 1) * bound
    end
    local weight = parameter(values, { classes, width }, device)
    local layer = Module(forward, { weight })
    layer.weight = weight
    layer._classes, layer._width = classes, width
    return layer
end
