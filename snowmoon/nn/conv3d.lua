-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")
local precision = require("snowmoon.core.precision")

local function contiguous(input)
    if layout.is_contiguous(tensor.state(input)) then return input end
    return input:clone({ memory_format = "contiguous" })
end

local function patches(self, input, shape)
    local groups = self.groups
    if groups > 1 then
        local batch, depth, height, width = unpack(shape)
        local channels = self.in_channels / groups
        input = contiguous(input):reshape({ batch, depth, height, width, groups, channels })
            :permute({ 5, 1, 2, 3, 4, 6 }):clone({ memory_format = "contiguous" })
            :reshape({ groups * batch, depth, height, width, channels })
    end
    return registry.call("unfold3d", input, self.kernel, self.stride, self.padding, self.dilation)
end

local function compute(self, input, weight_matrix, bias_vector)
    local shape = input:shape()
    assert(#shape == 5 and shape[5] == self.in_channels, "Conv3d expects [batch, depth, height, width, in_channels]")
    local groups, batch, weight = self.groups, shape[1], contiguous(weight_matrix)
    local windows = patches(self, input, shape)
    local _, depth, height, width = unpack(windows:shape())
    local rows, features = batch * depth * height * width, self.features
    local output
    if groups == 1 then
        output = windows:reshape({ rows, features }):matmul(weight:reshape({ self.out_channels, features }):transpose(1, 2))
    else
        local grouped = weight:reshape({ groups, self.out_channels / groups, features }):transpose(2, 3)
        output = windows:reshape({ groups, rows, features }):matmul(grouped):transpose(1, 2)
            :clone({ memory_format = "contiguous" })
    end
    output = output:reshape({ batch, depth, height, width, self.out_channels })
    return bias_vector and output + bias_vector or output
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

return function(in_channels, out_channels, kernel, options)
    assert(spatial.integer(in_channels, 1) and spatial.integer(out_channels, 1), "Conv3d channels must be positive integers")
    if options == nil then options = {} end
    assert(type(options) == "table", "expected Conv3d options table")
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation" or key == "bias"
            or key == "seed" or key == "device" or key == "groups" or key == "dtype" or key == "weight",
            "unknown Conv3d option: " .. tostring(key))
    end
    assert(options.bias == nil or type(options.bias) == "boolean" or tensor.state(options.bias) ~= nil,
        "Conv3d bias must be a boolean or tensor")
    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "bfloat16", "Conv3d dtype must be float32 or bfloat16")
    local target_device = binding.device(options.device, options.weight,
        type(options.bias) ~= "boolean" and options.bias or nil)
    kernel = spatial.triple(kernel, 1, "Conv3d kernel size")
    local stride = spatial.triple(options.stride == nil and 1 or options.stride, 1, "Conv3d stride")
    local padding = spatial.triple(options.padding == nil and 0 or options.padding, 0, "Conv3d padding")
    local dilation = spatial.triple(options.dilation == nil and 1 or options.dilation, 1, "Conv3d dilation")
    local groups = options.groups == nil and 1 or options.groups
    assert(spatial.integer(groups, 1), "Conv3d groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, "Conv3d groups must divide both channel counts")
    local in_group = in_channels / groups
    local features = kernel[1] * kernel[2] * kernel[3] * in_group
    assert(features * out_channels < 2^51, "Conv3d weights exceed the tensor allocation range")

    local weight_shape = { out_channels, kernel[1], kernel[2], kernel[3], in_group }
    local weight
    if options.weight ~= nil then
        weight = binding.tensor(options.weight, weight_shape, target_device, format, "Conv3d weight")
    else
        local draw = options.seed == nil and math.random or random(options.seed)
        local weights, bound = {}, math.sqrt(6 / features)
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
            format, "Conv3d bias"))
    elseif options.bias ~= false then
        if format == "bfloat16" then
            layer:register_parameter("bias", tape.require_grad(tensor.full({ out_channels }, 0,
                { device = target_device, dtype = "bfloat16" }), true))
        else
            local zeros = {}
            for i = 1, out_channels do zeros[i] = 0 end
            layer:register_parameter("bias", parameter(zeros, nil, target_device))
        end
    end
    layer.in_channels, layer.out_channels, layer.groups, layer.features = in_channels, out_channels, groups, features
    layer.kernel, layer.stride, layer.padding, layer.dilation = kernel, stride, padding, dilation
    return layer
end
