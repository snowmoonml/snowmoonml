local Module = require("snowmoon.nn.module")
local normalize = require("snowmoon.ops.composites.layer_norm")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local tensor = require("snowmoon.core.tensor")

local function forward(self, input)
    local shape = input:shape()
    local axis, width = #shape, self._width
    assert(shape[axis] == width, "LayerNorm expects its width on the last axis")
    local flatten = axis > 2 and input:device() == "cuda" and layout.is_contiguous(tensor.state(input))
    if flatten then
        -- Each row normalizes independently. The view lets CUDA use its matrix kernels.
        input, axis = input:reshape({ input:numel() / width, width }), 2
    end
    local output = normalize(input, axis, width, self._epsilon) * self.weight + self.bias
    return flatten and output:reshape(shape) or output
end

return function(width, epsilon, device)
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "LayerNorm width must be a positive integer")
    epsilon = epsilon == nil and 1e-5 or epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "LayerNorm epsilon must be positive and finite")
    local ones, zeros = {}, {}
    for index = 1, width do
        ones[index], zeros[index] = 1, 0
    end
    local gain, bias = parameter(ones, nil, device), parameter(zeros, nil, device)
    local layer = Module(forward, { gain, bias })
    layer.weight, layer.bias = gain, bias
    layer._width, layer._epsilon = width, epsilon
    return layer
end
