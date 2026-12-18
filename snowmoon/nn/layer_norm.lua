local Module = require("snowmoon.nn.module")
local normalize = require("snowmoon.ops.composites.layer_norm")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local policy = require("snowmoon.autograd.remat_policy")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function forward(self, input)
    local shape = input:shape()
    local axis, width = #shape, self._width
    assert(shape[axis] == width, "LayerNorm expects its width on the last axis")
    local cuda = input:device() == "cuda"
    local flatten = axis > 2 and cuda and layout.is_contiguous(tensor.state(input))
    if flatten then
        -- Each row normalizes independently. The view lets CUDA use its matrix kernels.
        input, axis = input:reshape({ input:numel() / width, width }), 2
    end
    local single_use = cuda and tape.recording() and tape.graph().single_use
    local select_replay = cuda and tape.recording() and tape.requires_grad(input) and policy.select
    local output = normalize(input, axis, width, self._epsilon, single_use, select_replay) * self.weight
    if self.bias then output = output + self.bias end
    return flatten and output:reshape(shape) or output
end

return function(width, epsilon, device, use_bias)
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "LayerNorm width must be a positive integer")
    epsilon = epsilon == nil and 1e-5 or epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "LayerNorm epsilon must be positive and finite")
    local ones, zeros = {}, {}
    for index = 1, width do
        ones[index] = 1
    end
    local gain, bias = parameter(ones, nil, device), nil
    if use_bias ~= false then
        for index = 1, width do zeros[index] = 0 end
        bias = parameter(zeros, nil, device)
    end
    local layer = Module(forward, { gain, bias })
    layer.weight, layer.bias = gain, bias
    layer._width, layer._epsilon = width, epsilon
    return layer
end
