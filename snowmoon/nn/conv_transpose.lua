-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local layout = require("snowmoon.core.layout")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

local function contiguous(value)
    if layout.is_contiguous(tensor.state(value)) then return value end
    return value:clone({ memory_format = "contiguous" })
end

local function output_extent(input, kernel, stride, padding, dilation, extra, requested)
    assert(input > 0, "transposed convolution requires non-empty spatial dimensions")
    local reach = (input - 1) * stride + (kernel - 1) * dilation + 1
    assert(reach + extra < 2^53, "transposed convolution output exceeds exact integer range")
    local base = reach - 2 * padding
    if requested ~= nil then
        assert(requested >= base and requested - base < stride,
            "transposed convolution output size is outside the range allowed by stride")
        return requested
    end
    local extent = base + extra
    assert(extent > 0, "transposed convolution output dimensions must be positive")
    return extent
end

local function projected_patches(self, input, batch, height, width)
    local rows = batch * height * width
    local groups, in_group, out_group = self.groups, self.in_channels / self.groups, self.out_channels / self.groups
    local features = self.kernel_h * self.kernel_w * out_group
    local weight = contiguous(self.weight)
    input = contiguous(input)
    local projected
    if groups == 1 then
        projected = input:reshape({ rows, in_group }):matmul(weight:reshape({ in_group, features }))
    else
        local grouped = input:reshape({ rows, groups, in_group }):transpose(1, 2)
        projected = grouped:matmul(weight:reshape({ groups, in_group, features }))
    end
    return projected:reshape({ groups * batch, height, width, self.kernel_h, self.kernel_w, out_group })
end

local function forward(self, input, output_size)
    local shape = input:shape()
    local rank = self.spatial_rank
    assert(#shape == rank + 2 and shape[rank + 2] == self.in_channels, self.name .. " input shape does not match its channels")
    local batch = shape[1]
    local height, width = rank == 1 and 1 or shape[2], shape[rank + 1]
    local requested_h, requested_w
    if output_size ~= nil then
        if rank == 1 then
            assert(spatial.integer(output_size, 1), "ConvTranspose1d output size must be a positive integer")
            requested_w = output_size
        else
            assert(type(output_size) == "table", "ConvTranspose2d output size must be a {height, width} pair")
            requested_h, requested_w = spatial.pair(output_size, 1, "ConvTranspose2d output size")
        end
    end
    local out_h = output_extent(height, self.kernel_h, self.stride_h, self.pad_h, self.dilation_h,
        self.output_pad_h, requested_h)
    local out_w = output_extent(width, self.kernel_w, self.stride_w, self.pad_w, self.dilation_w,
        self.output_pad_w, requested_w)
    local patches = projected_patches(self, input, batch, height, width)
    local output = registry.call("fold2d", patches, out_h, out_w, self.stride_h, self.stride_w,
        self.pad_h, self.pad_w, self.dilation_h, self.dilation_w)
    if self.groups > 1 then
        output = output:reshape({ self.groups, batch, out_h, out_w, self.out_channels / self.groups })
            :permute({ 2, 3, 4, 1, 5 }):clone({ memory_format = "contiguous" })
            :reshape({ batch, out_h, out_w, self.out_channels })
    end
    if self.bias then output = output + self.bias end
    if rank == 1 then output = output:reshape({ batch, out_w, self.out_channels }) end
    return output
end

local function make(rank, in_channels, out_channels, kernel, options)
    local name = rank == 1 and "ConvTranspose1d" or "ConvTranspose2d"
    assert(spatial.integer(in_channels, 1) and spatial.integer(out_channels, 1), name .. " channels must be positive integers")
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "output_padding" or key == "dilation"
            or key == "groups" or key == "bias" or key == "seed" or key == "device",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local function dimensions(value, minimum, neutral, field)
        if rank == 2 then return spatial.pair(value, minimum, name .. " " .. field) end
        assert(spatial.integer(value, minimum), "invalid " .. name .. " " .. field)
        return neutral, value
    end
    local kernel_h, kernel_w = dimensions(kernel, 1, 1, "kernel size")
    local stride_h, stride_w = dimensions(options.stride == nil and 1 or options.stride, 1, 1, "stride")
    local pad_h, pad_w = dimensions(options.padding == nil and 0 or options.padding, 0, 0, "padding")
    local dilation_h, dilation_w = dimensions(options.dilation == nil and 1 or options.dilation, 1, 1, "dilation")
    local extra_h, extra_w = dimensions(options.output_padding == nil and 0 or options.output_padding, 0, 0, "output_padding")
    assert(extra_h < math.max(stride_h, dilation_h) and extra_w < math.max(stride_w, dilation_w),
        name .. " output_padding must be smaller than stride or dilation on each axis")
    assert(options.bias == nil or type(options.bias) == "boolean", name .. " bias must be a boolean")
    local groups = options.groups == nil and 1 or options.groups
    assert(spatial.integer(groups, 1), name .. " groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, name .. " groups must divide both channel counts")

    local out_group = out_channels / groups
    local features = kernel_h * kernel_w * out_group
    assert(features * in_channels < 2^51, name .. " weights exceed the tensor allocation range")
    local draw = options.seed == nil and math.random or random(options.seed)
    local weights, bound = {}, math.sqrt(6 / features)
    for i = 1, features * in_channels do weights[i] = (2 * draw() - 1) * bound end
    local weight_shape = rank == 1 and { in_channels, kernel_w, out_group } or { in_channels, kernel_h, kernel_w, out_group }
    local layer = Module(forward):register_parameter("weight", parameter(weights, weight_shape, options.device))
    if options.bias ~= false then
        local zeros = {}
        for i = 1, out_channels do zeros[i] = 0 end
        layer:register_parameter("bias", parameter(zeros, nil, options.device))
    end
    layer.spatial_rank, layer.name = rank, name
    layer.in_channels, layer.out_channels, layer.groups = in_channels, out_channels, groups
    layer.kernel_h, layer.kernel_w, layer.stride_h, layer.stride_w = kernel_h, kernel_w, stride_h, stride_w
    layer.pad_h, layer.pad_w, layer.dilation_h, layer.dilation_w = pad_h, pad_w, dilation_h, dilation_w
    layer.output_pad_h, layer.output_pad_w = extra_h, extra_w
    return layer
end

return {
    ConvTranspose1d = function(...) return make(1, ...) end,
    ConvTranspose2d = function(...) return make(2, ...) end,
}
