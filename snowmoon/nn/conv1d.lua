-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local precision = require("snowmoon.core.precision")

local function unfold(self, input)
    return input:unfold1d(self.width, self.stride, self.padding, self.dilation)
end

local function grouped(self, input, shape, weight_matrix)
    local batch, time = unpack(shape)
    local groups = self.groups
    local in_group, out_group = self.in_channels / groups, self.out_channels / groups
    if not layout.is_contiguous(tensor.state(input)) then
        input = input:clone({ memory_format = "contiguous" })
    end
    local planes = input:reshape({ batch, time, groups, in_group }):permute({ 3, 1, 2, 4 })
        :clone({ memory_format = "contiguous" }):reshape({ groups * batch, time, in_group })
    local windows = unfold(self, planes)
    local frames, features = windows:shape()[2], self.width * in_group
    local columns = windows:reshape({ groups, batch * frames, features })
    local weights = weight_matrix:reshape({ groups, out_group, features }):transpose(2, 3)
    return columns:matmul(weights):transpose(1, 2):clone({ memory_format = "contiguous" })
        :reshape({ batch, frames, self.out_channels })
end

local function compute(self, input, weight_matrix, bias_vector)
    local shape = input:shape()
    assert(#shape == 3 and shape[3] == self.in_channels, "Conv1d expects [batch, time, in_channels]")
    if self.groups > 1 then
        local output = grouped(self, input, shape, weight_matrix)
        return bias_vector and output + bias_vector or output
    end
    local windows = unfold(self, input)
    local batch, time = shape[1], windows:shape()[2]
    local features = self.width * self.in_channels
    local columns = windows:reshape({ batch * time, features })
    local weight = weight_matrix:reshape({ self.out_channels, features }):transpose(1, 2)
    local output = columns:matmul(weight)
    if bias_vector then output = output + bias_vector end
    return output:reshape({ batch, time, self.out_channels })
end

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function forward(self, input)
    local weight, bias = self.weight, self.bias
    if weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
    if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    if input:dtype() == "bfloat16"
        and (input:device() == "cpu" or precision.get("autocast") == "float32") then
        return compute(self, input:cast("float32"), weight, bias):cast("bfloat16")
    end
    return storage_cast(compute(self, input, weight, bias), input)
end

local function positive_integer(value)
    return type(value) == "number" and value >= 1 and value % 1 == 0
end

return function(in_channels, out_channels, width, options)
    assert(positive_integer(in_channels) and positive_integer(out_channels) and positive_integer(width),
        "Conv1d channels and width must be positive integers")
    assert(options == nil or type(options) == "table", "expected Conv1d options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation" or key == "seed" or key == "device"
            or key == "groups" or key == "bias" or key == "dtype" or key == "weight",
            "unknown Conv1d option: " .. tostring(key))
    end
    assert(options.bias == nil or type(options.bias) == "boolean" or tensor.state(options.bias) ~= nil,
        "Conv1d bias must be a boolean or tensor")
    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "bfloat16", "Conv1d dtype must be float32 or bfloat16")
    local target_device = binding.device(options.device, options.weight,
        type(options.bias) ~= "boolean" and options.bias or nil)
    local stride = options.stride == nil and 1 or options.stride
    local padding = options.padding == nil and 0 or options.padding
    local dilation = options.dilation == nil and 1 or options.dilation
    assert(positive_integer(stride), "Conv1d stride must be a positive integer")
    assert(positive_integer(dilation) and dilation <= 2^51, "Conv1d dilation must be a positive integer no greater than 2^51")
    assert(type(padding) == "number" and padding >= 0 and padding < 2^51 and padding % 1 == 0,
        "Conv1d padding must be a non-negative integer")
    local groups = options.groups == nil and 1 or options.groups
    assert(positive_integer(groups), "Conv1d groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, "Conv1d groups must divide both channel counts")
    local in_group = in_channels / groups
    local features = in_group * width
    assert(features * out_channels < 2^51, "Conv1d weights exceed the tensor allocation range")

    local weight_shape = { out_channels, width, in_group }
    local weight
    if options.weight ~= nil then
        weight = binding.tensor(options.weight, weight_shape, target_device, format, "Conv1d weight")
    else
        local draw = options.seed == nil and math.random or random(options.seed)
        local bound = math.sqrt(6 / features)
        local weights = {}
        for i = 1, features * out_channels do weights[i] = (2 * draw() - 1) * bound end
        if format == "bfloat16" then
            weight = tape.require_grad(tensor.new(weights, weight_shape,
                { device = target_device, dtype = "bfloat16" }), true)
        else
            weight = parameter(weights, weight_shape, target_device)
        end
    end
    local layer = Module(forward):register_parameter("weight", weight)
    if type(options.bias) ~= "boolean" and options.bias ~= nil then
        layer:register_parameter("bias", binding.tensor(options.bias, { out_channels }, target_device,
            format, "Conv1d bias"))
    elseif options.bias ~= false then
        if format == "bfloat16" then
            layer:register_parameter("bias", tape.require_grad(tensor.full({ out_channels }, 0,
                { device = target_device, dtype = "bfloat16" }), true))
        else
            local biases = {}
            for i = 1, out_channels do biases[i] = 0 end
            layer:register_parameter("bias", parameter(biases, nil, target_device))
        end
    end
    layer.in_channels, layer.out_channels = in_channels, out_channels
    layer.groups = groups
    layer.width, layer.stride, layer.padding = width, stride, padding
    layer.dilation = dilation
    return layer
end
