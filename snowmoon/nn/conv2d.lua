-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local depthwise = require("snowmoon.ops.primitives.depthwise2d")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local spatial = require("snowmoon.nn.spatial")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local precision = require("snowmoon.core.precision")

local function windows(self, input)
    return registry.call("unfold2d", input, self.kernel_h, self.kernel_w,
        self.stride_h, self.stride_w, self.pad_h, self.pad_w, self.dilation_h, self.dilation_w)
end

local function grouped(self, input, shape, weight_matrix, bias_vector)
    local batch, height, width = unpack(shape)
    local groups, in_group, out_group = self.groups, self.in_channels / self.groups, self.out_channels / self.groups
    local device = input:device()
    if not layout.is_contiguous(tensor.state(input)) then input = input:to(device) end
    local planes = input:reshape({ batch, height, width, groups, in_group }):permute({ 4, 1, 2, 3, 5 })
        :to(device):reshape({ groups * batch, height, width, in_group })
    local patches = windows(self, planes)
    local _, out_h, out_w = unpack(patches:shape())
    local rows, features = batch * out_h * out_w, self.kernel_h * self.kernel_w * in_group
    local columns = patches:reshape({ groups, rows, features })
    local weights = weight_matrix:reshape({ groups, out_group, features }):transpose(2, 3)
    local output = columns:matmul(weights):transpose(1, 2):to(device)
        :reshape({ batch, out_h, out_w, self.out_channels })
    return bias_vector and output + bias_vector or output
end

local function compute(self, input, weight_matrix, bias_vector)
    local shape = input:shape()
    assert(#shape == 4 and shape[4] == self.in_channels, "Conv2d expects [batch, height, width, in_channels]")
    if self.groups == self.in_channels and self.groups == self.out_channels and self.groups > 1
        and self.kernel_h == 3 and self.kernel_w == 3 and self.stride_h == 1 and self.stride_w == 1
        and self.dilation_h == 1 and self.dilation_w == 1
        and self.pad_h == 1 and self.pad_w == 1 and not registry.higher_order()
        and depthwise.eligible(input, weight_matrix) then
        local output = registry.call("depthwise2d", input, weight_matrix)
        return bias_vector and output + bias_vector or output
    end
    if self.groups > 1 then return grouped(self, input, shape, weight_matrix, bias_vector) end
    local batch, height, width = unpack(shape)
    local features = self.kernel_h * self.kernel_w * self.in_channels
    local columns
    if self.kernel_h == 1 and self.kernel_w == 1 and self.stride_h == 1 and self.stride_w == 1
        and self.pad_h == 0 and self.pad_w == 0 and input:dtype() == "float32"
        and layout.is_contiguous(tensor.state(input)) then
        columns = input:reshape({ batch * height * width, features })
    else
        local patches = windows(self, input)
        batch, height, width = unpack(patches:shape())
        columns = patches:reshape({ batch * height * width, features })
    end
    local weight = weight_matrix:reshape({ self.out_channels, features }):transpose(1, 2)
    local output = columns:matmul(weight)
    if bias_vector then output = output + bias_vector end
    return output:reshape({ batch, height, width, self.out_channels })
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
    assert(spatial.integer(in_channels, 1) and spatial.integer(out_channels, 1), "Conv2d channels must be positive integers")
    assert(options == nil or type(options) == "table", "expected Conv2d options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation" or key == "bias"
            or key == "seed" or key == "device" or key == "groups" or key == "dtype" or key == "weight",
            "unknown Conv2d option: " .. tostring(key))
    end
    assert(options.bias == nil or type(options.bias) == "boolean" or tensor.state(options.bias) ~= nil,
        "Conv2d bias must be a boolean or tensor")
    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "bfloat16", "Conv2d dtype must be float32 or bfloat16")
    local target_device = binding.device(options.device, options.weight,
        type(options.bias) ~= "boolean" and options.bias or nil)
    local kernel_h, kernel_w = spatial.pair(kernel, 1, "Conv2d kernel size")
    local stride_h, stride_w = spatial.pair(options.stride == nil and 1 or options.stride, 1, "Conv2d stride")
    local pad_h, pad_w = spatial.pair(options.padding == nil and 0 or options.padding, 0, "Conv2d padding")
    local dilation_h, dilation_w = spatial.pair(options.dilation == nil and 1 or options.dilation, 1, "Conv2d dilation")
    local groups = options.groups == nil and 1 or options.groups
    assert(spatial.integer(groups, 1), "Conv2d groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, "Conv2d groups must divide both channel counts")
    local in_group = in_channels / groups
    local features = kernel_h * kernel_w * in_group
    assert(features * out_channels < 2^51, "Conv2d weights exceed the tensor allocation range")

    local weight_shape = { out_channels, kernel_h, kernel_w, in_group }
    local weight, bias
    if options.weight ~= nil then
        weight = binding.tensor(options.weight, weight_shape, target_device, format, "Conv2d weight")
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
    if type(options.bias) ~= "boolean" and options.bias ~= nil then
        bias = binding.tensor(options.bias, { out_channels }, target_device, format, "Conv2d bias")
    elseif options.bias ~= false then
        if format == "bfloat16" then
            bias = tape.require_grad(tensor.full({ out_channels }, 0,
                { device = target_device, dtype = "bfloat16" }), true)
        else
            local zeros = {}
            for i = 1, out_channels do zeros[i] = 0 end
            bias = parameter(zeros, nil, target_device)
        end
    end
    local layer = Module(forward):register_parameter("weight", weight)
    if bias then layer:register_parameter("bias", bias) end
    layer.in_channels, layer.out_channels = in_channels, out_channels
    layer.groups = groups
    layer.kernel_h, layer.kernel_w = kernel_h, kernel_w
    layer.stride_h, layer.stride_w = stride_h, stride_w
    layer.pad_h, layer.pad_w = pad_h, pad_w
    layer.dilation_h, layer.dilation_w = dilation_h, dilation_w
    return layer
end
