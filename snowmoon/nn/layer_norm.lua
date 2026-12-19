local Module = require("snowmoon.nn.module")
local normalize = require("snowmoon.ops.composites.layer_norm")
local layout = require("snowmoon.core.layout")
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
    local shape, options = { width }, { device = device }
    local gain = tape.require_grad(tensor.full(shape, 1, options), true)
    local bias
    if use_bias ~= false then
        bias = tape.require_grad(tensor.full(shape, 0, options), true)
    end
    local layer = Module(forward):register_parameter("weight", gain)
    if bias then layer:register_parameter("bias", bias) end
    layer._width, layer._epsilon = width, epsilon
    return layer
end
