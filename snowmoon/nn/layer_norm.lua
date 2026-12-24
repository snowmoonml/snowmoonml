-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda_layer_norm = require("snowmoon.backend.cuda.layer_norm")
local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local normalize = require("snowmoon.ops.composites.layer_norm")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local fields = { epsilon = true, device = true, weight = true, bias = true }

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
    local recording = cuda and not capture.current() and tape.recording()
    if cuda and self.bias ~= nil and input:dtype() == "float32" and input:numel() > 0
        and axis <= 2 and width <= cuda_layer_norm.max_width
        and layout.is_contiguous(tensor.state(input))
        and layout.is_contiguous(tensor.state(self.weight))
        and layout.is_contiguous(tensor.state(self.bias))
        and tensor.state(self.weight).buffer.dtype == "float32"
        and tensor.state(self.bias).buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.forward_active() and not registry.higher_order() then
        local tracked = registry.tracked(input) or registry.tracked(self.weight) or registry.tracked(self.bias)
        local operation = tracked and "layer_norm_affine_cuda_rows" or "layer_norm_affine_rows"
        local output = registry.call(operation, input, self.weight, self.bias, self._epsilon)
        return flatten and output:reshape(shape) or output
    end
    local single_use = recording and tape.graph().single_use
    local select_replay = recording and tape.requires_grad(input) and policy.select
    local output = normalize(input, axis, width, self._epsilon, single_use, select_replay) * self.weight
    if self.bias then output = output + self.bias end
    return flatten and output:reshape(shape) or output
end

return function(width, epsilon, device, use_bias)
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "LayerNorm width must be a positive integer")
    local gain, bias
    local shape = { width }
    if type(epsilon) == "table" then
        assert(device == nil and use_bias == nil, "LayerNorm options cannot be combined with positional arguments")
        local options = epsilon
        binding.options(options, fields, "LayerNorm")
        device = binding.device(options.device, options.weight, options.bias)
        epsilon, use_bias = options.epsilon, options.bias
        if options.weight ~= nil then gain = binding.tensor(options.weight, shape, device, "float32", "LayerNorm weight") end
        if use_bias ~= nil and type(use_bias) ~= "boolean" then
            bias = binding.tensor(use_bias, shape, device, "float32", "LayerNorm bias")
        end
    end
    epsilon = epsilon == nil and 1e-5 or epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "LayerNorm epsilon must be positive and finite")
    local options = { device = device }
    gain = gain or tape.require_grad(tensor.full(shape, 1, options), true)
    if not bias and use_bias ~= false then
        bias = tape.require_grad(tensor.full(shape, 0, options), true)
    end
    local layer = Module(forward):register_parameter("weight", gain)
    if bias then layer:register_parameter("bias", bias) end
    layer._width, layer._epsilon = width, epsilon
    return layer
end
