-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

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

local function forward(self, input)
    local shape = input:shape()
    assert(#shape == 5 and shape[5] == self.in_channels, "Conv3d expects [batch, depth, height, width, in_channels]")
    local groups, batch, weight = self.groups, shape[1], contiguous(self.weight)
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
    return self.bias and output + self.bias or output
end

return function(in_channels, out_channels, kernel, options)
    assert(spatial.integer(in_channels, 1) and spatial.integer(out_channels, 1), "Conv3d channels must be positive integers")
    if options == nil then options = {} end
    assert(type(options) == "table", "expected Conv3d options table")
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation" or key == "bias"
            or key == "seed" or key == "device" or key == "groups", "unknown Conv3d option: " .. tostring(key))
    end
    kernel = spatial.triple(kernel, 1, "Conv3d kernel size")
    local stride = spatial.triple(options.stride == nil and 1 or options.stride, 1, "Conv3d stride")
    local padding = spatial.triple(options.padding == nil and 0 or options.padding, 0, "Conv3d padding")
    local dilation = spatial.triple(options.dilation == nil and 1 or options.dilation, 1, "Conv3d dilation")
    local groups = options.groups == nil and 1 or options.groups
    assert(spatial.integer(groups, 1), "Conv3d groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, "Conv3d groups must divide both channel counts")
    assert(options.bias == nil or type(options.bias) == "boolean", "Conv3d bias must be a boolean")
    local in_group = in_channels / groups
    local features = kernel[1] * kernel[2] * kernel[3] * in_group
    assert(features * out_channels < 2^51, "Conv3d weights exceed the tensor allocation range")

    local draw = options.seed == nil and math.random or random(options.seed)
    local weights, bound = {}, math.sqrt(6 / features)
    for i = 1, features * out_channels do weights[i] = (2 * draw() - 1) * bound end
    local weight = parameter(weights, { out_channels, kernel[1], kernel[2], kernel[3], in_group }, options.device)
    local layer = Module(forward):register_parameter("weight", weight)
    if options.bias ~= false then
        local zeros = {}
        for i = 1, out_channels do zeros[i] = 0 end
        layer:register_parameter("bias", parameter(zeros, nil, options.device))
    end
    layer.in_channels, layer.out_channels, layer.groups, layer.features = in_channels, out_channels, groups, features
    layer.kernel, layer.stride, layer.padding, layer.dilation = kernel, stride, padding, dilation
    return layer
end
