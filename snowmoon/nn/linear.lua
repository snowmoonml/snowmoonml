local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")

local function forward(self, input)
    local output = input:matmul(self.weight:transpose(1, 2))
    return self.bias and output + self.bias or output
end

return function(input_features, output_features, seed, device, use_bias)
    assert(type(input_features) == "number" and input_features >= 1 and input_features % 1 == 0,
        "Linear input features must be a positive integer")
    assert(type(output_features) == "number" and output_features >= 1 and output_features % 1 == 0,
        "Linear output features must be a positive integer")
    local size = input_features * output_features
    assert(size < 2^51, "Linear weights exceed the tensor allocation range")

    local draw = seed == nil and math.random or random(seed)
    local bound = math.sqrt(6 / input_features)
    local weights = {}
    for index = 1, size do
        weights[index] = (2 * draw() - 1) * bound
    end
    local weight = parameter(weights, { output_features, input_features }, device)
    local bias
    if use_bias ~= false then
        local biases = {}
        for index = 1, output_features do biases[index] = 0 end
        bias = parameter(biases, nil, device)
    end
    local layer = Module(forward):register_parameter("weight", weight)
    if bias then layer:register_parameter("bias", bias) end
    return layer
end
