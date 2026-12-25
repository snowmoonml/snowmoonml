-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local functional = require("snowmoon.nn.functional")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, device = true, weight = true, bias = true, dtype = true }
local bilinear = {}

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

bilinear.bilinear = functional.bilinear

function bilinear.Bilinear(in1_features, in2_features, out_features, options)
    local in1 = positive_integer(in1_features, "Bilinear in1_features")
    local in2 = positive_integer(in2_features, "Bilinear in2_features")
    local out_features_count = positive_integer(out_features, "Bilinear out_features")
    if options == nil then options = {} end
    assert(type(options) == "table", "Bilinear options must be a table")
    binding.options(options, fields, "Bilinear")
    local target = binding.device(options.device, options.weight, options.bias)
    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "bfloat16", "Bilinear dtype must be float32 or bfloat16")
    local weight_shape = { out_features_count, in1, in2 }
    local weight, bias
    if options.weight ~= nil then
        weight = binding.tensor(options.weight, weight_shape, target, format, "Bilinear weight")
    end
    if options.bias ~= nil and type(options.bias) ~= "boolean" then
        bias = binding.tensor(options.bias, { out_features_count }, target, format, "Bilinear bias")
    end
    local use_bias = options.bias ~= false
    local size = out_features_count * in1 * in2
    assert(size < 2^51, "Bilinear weights exceed the tensor allocation range")
    local draw = options.seed == nil and math.random or random(options.seed)
    local bound = 1 / math.sqrt(in1)
    if not weight then
        local values = {}
        for index = 1, size do values[index] = (2 * draw() - 1) * bound end
        if format == "bfloat16" then
            weight = tape.require_grad(tensor.new(values, weight_shape,
                { device = target, dtype = "bfloat16" }), true)
        else
            weight = parameter(values, weight_shape, target)
        end
    end
    if not bias and use_bias then
        local values = {}
        for index = 1, out_features_count do values[index] = (2 * draw() - 1) * bound end
        if format == "bfloat16" then
            bias = tape.require_grad(tensor.new(values, { out_features_count },
                { device = target, dtype = "bfloat16" }), true)
        else
            bias = parameter(values, { out_features_count }, target)
        end
    end
    local layer = Module(function(self, input1, input2)
        return bilinear.bilinear(input1, input2, self.weight, self.bias)
    end):register_parameter("weight", weight)
    if bias then layer:register_parameter("bias", bias) end
    layer.in1_features, layer.in2_features, layer.out_features = in1, in2, out_features_count
    return layer
end

return bilinear
