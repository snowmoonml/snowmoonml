-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local binding = require("snowmoon.nn.parameter_binding")
local precision = require("snowmoon.core.precision")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, device = true, weight = true, bias = true, dtype = true }
local linear = {}

function linear.forward(self, input)
    local input_state = tensor.state(input)
    local weight = self.weight
    if weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
    local bias = self.bias
    if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    if input_state and input_state.buffer.dtype == "bfloat16"
        and weight:dtype() == "float32"
        and (input_state.buffer.device == "cpu" or precision.get("autocast") == "float32") then
        local output = input:cast("float32"):matmul(weight:transpose(1, 2))
        if bias then output = output + bias end
        return output:cast("bfloat16")
    end
    local output = input:matmul(weight:transpose(1, 2))
    local storage = precision.get("activations")
    if bias then
        if output:device() == "cuda" and dtype.is_narrow_float(storage) then
            return registry.call("linear_bias", output, bias)
        end
        return output + bias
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

    local weight, bias, format
    local shape = { output_features, input_features }
    if type(seed) == "table" then
        assert(device == nil and use_bias == nil, "Linear options cannot be combined with positional arguments")
        local options = seed
        binding.options(options, fields, "Linear")
        device = binding.device(options.device, options.weight, options.bias)
        seed, use_bias = options.seed, options.bias
        local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
        format = options.dtype
        if format == nil then
            local supplied = supplied_weight or supplied_bias
            format = supplied and supplied.buffer.dtype or "float32"
        end
        assert(format == "float32" or format == "bfloat16", "Linear dtype must be float32 or bfloat16")
        if options.weight ~= nil then
            weight = binding.tensor(options.weight, shape, device, format, "Linear weight")
        end
        if use_bias ~= nil and type(use_bias) ~= "boolean" then
            bias = binding.tensor(use_bias, { output_features }, device, format, "Linear bias")
        end
    else
        format = "float32"
    end
    if not weight then
        local draw = seed == nil and math.random or random(seed)
        local bound = math.sqrt(6 / input_features)
        local weights = {}
        for index = 1, size do weights[index] = (2 * draw() - 1) * bound end
        if format == "bfloat16" then
            weight = tape.require_grad(tensor.new(weights, shape, { device = device, dtype = "bfloat16" }), true)
        else
            weight = parameter(weights, shape, device)
        end
    end
    if not bias and use_bias ~= false then
        if format == "bfloat16" then
            bias = tape.require_grad(tensor.full({ output_features }, 0, { device = device, dtype = "bfloat16" }), true)
        else
            bias = tensor.full({ output_features }, 0, { device = device }):requires_grad_()
        end
    end
    local layer = Module(linear.forward):register_parameter("weight", weight)
    if bias then layer:register_parameter("bias", bias) end
    return layer
end

return linear
