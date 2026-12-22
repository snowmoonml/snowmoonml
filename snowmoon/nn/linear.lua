-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local binding = require("snowmoon.nn.parameter_binding")
local precision = require("snowmoon.core.precision")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, device = true, weight = true, bias = true }
local linear = {}

function linear.forward(self, input)
    local output = input:matmul(self.weight:transpose(1, 2))
    local storage = precision.get("activations")
    if self.bias then
        if output:device() == "cuda" and dtype.is_narrow_float(storage) then
            return registry.call("linear_bias", output, self.bias)
        end
        return output + self.bias
    end
    if output:device() == "cuda" and output:dtype() == "float32" and dtype.is_narrow_float(storage)
        and not registry.higher_order() then
        return output:cast(storage)
    end
    return output
end

function linear.new(input_features, output_features, seed, device, use_bias)
    assert(type(input_features) == "number" and input_features >= 1 and input_features % 1 == 0,
        "Linear input features must be a positive integer")
    assert(type(output_features) == "number" and output_features >= 1 and output_features % 1 == 0,
        "Linear output features must be a positive integer")
    local size = input_features * output_features
    assert(size < 2^51, "Linear weights exceed the tensor allocation range")

    local weight, bias
    local shape = { output_features, input_features }
    if type(seed) == "table" then
        assert(device == nil and use_bias == nil, "Linear options cannot be combined with positional arguments")
        local options = seed
        binding.options(options, fields, "Linear")
        device = binding.device(options.device, options.weight, options.bias)
        seed, use_bias = options.seed, options.bias
        if options.weight ~= nil then weight = binding.tensor(options.weight, shape, device, "float32", "Linear weight") end
        if use_bias ~= nil and type(use_bias) ~= "boolean" then
            bias = binding.tensor(use_bias, { output_features }, device, "float32", "Linear bias")
        end
    end
    if not weight then
        local draw = seed == nil and math.random or random(seed)
        local bound = math.sqrt(6 / input_features)
        local weights = {}
        for index = 1, size do weights[index] = (2 * draw() - 1) * bound end
        weight = parameter(weights, shape, device)
    end
    if not bias and use_bias ~= false then
        bias = tensor.full({ output_features }, 0, { device = device }):requires_grad_()
    end
    local layer = Module(linear.forward):register_parameter("weight", weight)
    if bias then layer:register_parameter("bias", bias) end
    return layer
end

return linear
