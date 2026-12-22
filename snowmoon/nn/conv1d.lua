-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local tensor = require("snowmoon.core.tensor")

local function unfold(self, input)
    return input:unfold1d(self.width, self.stride, self.padding, self.dilation)
end

local function grouped(self, input, shape)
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
    local weights = self.weight:reshape({ groups, out_group, features }):transpose(2, 3)
    return columns:matmul(weights):transpose(1, 2):clone({ memory_format = "contiguous" })
        :reshape({ batch, frames, self.out_channels })
end

local function forward(self, input)
    local shape = input:shape()
    assert(#shape == 3 and shape[3] == self.in_channels, "Conv1d expects [batch, time, in_channels]")
    if self.groups > 1 then
        local output = grouped(self, input, shape)
        return self.bias and output + self.bias or output
    end
    local windows = unfold(self, input)
    local batch, time = shape[1], windows:shape()[2]
    local features = self.width * self.in_channels
    local columns = windows:reshape({ batch * time, features })
    local weight = self.weight:reshape({ self.out_channels, features }):transpose(1, 2)
    local output = columns:matmul(weight)
    if self.bias then output = output + self.bias end
    return output:reshape({ batch, time, self.out_channels })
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
            or key == "groups" or key == "bias",
            "unknown Conv1d option: " .. tostring(key))
    end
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
    assert(options.bias == nil or type(options.bias) == "boolean", "Conv1d bias must be a boolean")
    local in_group = in_channels / groups
    local features = in_group * width
    assert(features * out_channels < 2^51, "Conv1d weights exceed the tensor allocation range")

    local draw = options.seed == nil and math.random or random(options.seed)
    local bound = math.sqrt(6 / features)
    local weights = {}
    for i = 1, features * out_channels do weights[i] = (2 * draw() - 1) * bound end
    local weight = parameter(weights, { out_channels, width, in_group }, options.device)
    local layer = Module(forward):register_parameter("weight", weight)
    if options.bias ~= false then
        local biases = {}
        for i = 1, out_channels do biases[i] = 0 end
        layer:register_parameter("bias", parameter(biases, nil, options.device))
    end
    layer.in_channels, layer.out_channels = in_channels, out_channels
    layer.groups = groups
    layer.width, layer.stride, layer.padding = width, stride, padding
    layer.dilation = dilation
    return layer
end
