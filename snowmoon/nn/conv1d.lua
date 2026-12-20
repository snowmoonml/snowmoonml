local Module = require("snowmoon.nn.module")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")

local function forward(self, input)
    local shape = input:shape()
    assert(#shape == 3 and shape[3] == self.in_channels, "Conv1d expects [batch, time, in_channels]")
    local windows = input:unfold1d(self.width, self.stride, self.padding, self.dilation)
    local batch, time = shape[1], windows:shape()[2]
    local features = self.width * self.in_channels
    local columns = windows:reshape({ batch * time, features })
    local weight = self.weight:reshape({ self.out_channels, features }):transpose(1, 2)
    return (columns:matmul(weight) + self.bias):reshape({ batch, time, self.out_channels })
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
        assert(key == "stride" or key == "padding" or key == "dilation" or key == "seed" or key == "device",
            "unknown Conv1d option: " .. tostring(key))
    end
    local stride = options.stride == nil and 1 or options.stride
    local padding = options.padding == nil and 0 or options.padding
    local dilation = options.dilation == nil and 1 or options.dilation
    assert(positive_integer(stride), "Conv1d stride must be a positive integer")
    assert(positive_integer(dilation) and dilation <= 2^51, "Conv1d dilation must be a positive integer no greater than 2^51")
    assert(type(padding) == "number" and padding >= 0 and padding < 2^51 and padding % 1 == 0,
        "Conv1d padding must be a non-negative integer")
    local features = in_channels * width
    assert(features * out_channels < 2^51, "Conv1d weights exceed the tensor allocation range")

    local draw = options.seed == nil and math.random or random(options.seed)
    local bound = math.sqrt(6 / features)
    local weights, biases = {}, {}
    for i = 1, features * out_channels do weights[i] = (2 * draw() - 1) * bound end
    for i = 1, out_channels do biases[i] = 0 end
    local weight = parameter(weights, { out_channels, width, in_channels }, options.device)
    local bias = parameter(biases, nil, options.device)
    local layer = Module(forward):register_parameter("weight", weight):register_parameter("bias", bias)
    layer.in_channels, layer.out_channels = in_channels, out_channels
    layer.width, layer.stride, layer.padding = width, stride, padding
    layer.dilation = dilation
    return layer
end
