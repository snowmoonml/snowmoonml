local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")

return function(width, epsilon, device)
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "LayerNorm width must be a positive integer")
    epsilon = epsilon == nil and 1e-5 or epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "LayerNorm epsilon must be positive and finite")
    local ones, zeros = {}, {}
    for index = 1, width do
        ones[index], zeros[index] = 1, 0
    end
    local gain, bias = parameter(ones, nil, device), parameter(zeros, nil, device)
    local layer = Module(function(_, input)
        local shape = input:shape()
        local axis = #shape
        assert(shape[axis] == width, "LayerNorm expects its width on the last axis")
        local centered = input - input:sum(axis, true) / width
        local variance = (centered * centered):sum(axis, true) / width
        return centered / (variance + epsilon):sqrt() * gain + bias
    end, { gain, bias })
    layer.weight, layer.bias = gain, bias
    return layer
end
