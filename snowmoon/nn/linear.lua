local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")

local function forward(self, input)
    return input:matmul(self.weight:transpose(1, 2)) + self.bias
end

return function(input_features, output_features, seed, device)
    assert(type(input_features) == "number" and input_features >= 1 and input_features % 1 == 0,
        "Linear input features must be a positive integer")
    assert(type(output_features) == "number" and output_features >= 1 and output_features % 1 == 0,
        "Linear output features must be a positive integer")
    local size = input_features * output_features
    assert(size < 2^51, "Linear weights exceed the tensor allocation range")

    local draw = seed == nil and math.random or random(seed)
    local bound = math.sqrt(6 / input_features)
    local weights, biases = {}, {}
    for index = 1, size do
        weights[index] = (2 * draw() - 1) * bound
    end
    for index = 1, output_features do
        biases[index] = 0
    end
    local weight = parameter(weights, { output_features, input_features }, device)
    local bias = parameter(biases, nil, device)
    local layer = Module(forward, { weight, bias })
    layer.weight, layer.bias = weight, bias
    return layer
end
