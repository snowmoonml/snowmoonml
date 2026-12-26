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

local function projected_patches(self, input, batch, depth, height, width, weight_matrix)
    local rank = self.spatial_rank
    local rows = batch * depth * height * width
    local groups, in_group, out_group = self.groups, self.in_channels / self.groups, self.out_channels / self.groups
    local features = self.kernel_d * self.kernel_h * self.kernel_w * out_group
    local weight = contiguous(weight_matrix)
    input = contiguous(input)
    local projected
    if groups == 1 then
        projected = input:reshape({ rows, in_group }):matmul(weight:reshape({ in_group, features }))
    else
        local grouped = input:reshape({ rows, groups, in_group }):transpose(1, 2)
        projected = grouped:matmul(weight:reshape({ groups, in_group, features }))
    end
    if rank == 3 then
        return projected:reshape({ groups * batch, depth, height, width,
            self.kernel_d, self.kernel_h, self.kernel_w, out_group })
    end
    return projected:reshape({ groups * batch, height, width, self.kernel_h, self.kernel_w, out_group })
end

local function compute(self, input, output_size, weight_matrix, bias_vector)
    local shape = input:shape()
    local rank = self.spatial_rank
    assert(#shape == rank + 2 and shape[rank + 2] == self.in_channels, self.name .. " input shape does not match its channels")
    local batch = shape[1]
    local depth, height, width
    if rank == 3 then
        depth, height, width = shape[2], shape[3], shape[4]
    elseif rank == 2 then
        depth, height, width = 1, shape[2], shape[3]
    else
        depth, height, width = 1, 1, shape[2]
    end
    local requested_d, requested_h, requested_w
    if output_size ~= nil then
        if rank == 1 then
            assert(spatial.integer(output_size, 1), "ConvTranspose1d output size must be a positive integer")
            requested_w = output_size
        elseif rank == 2 then
            assert(type(output_size) == "table", "ConvTranspose2d output size must be a {height, width} pair")
            requested_h, requested_w = spatial.pair(output_size, 1, "ConvTranspose2d output size")
        else
            assert(type(output_size) == "table", "ConvTranspose3d output size must be a {depth, height, width} triple")
            local triple = spatial.triple(output_size, 1, "ConvTranspose3d output size")
            requested_d, requested_h, requested_w = triple[1], triple[2], triple[3]
        end
    end
    local out_d = rank == 3 and output_extent(depth, self.kernel_d, self.stride_d, self.pad_d,
        self.dilation_d, self.output_pad_d, requested_d) or 1
    local out_h = output_extent(height, self.kernel_h, self.stride_h, self.pad_h, self.dilation_h,
        self.output_pad_h, requested_h)
    local out_w = output_extent(width, self.kernel_w, self.stride_w, self.pad_w, self.dilation_w,
        self.output_pad_w, requested_w)
    local patches = projected_patches(self, input, batch, depth, height, width, weight_matrix)
    local output
    if rank == 3 then
        output = registry.call("fold3d", patches,
            { self.groups * batch, out_d, out_h, out_w, self.out_channels / self.groups },
            { self.stride_d, self.stride_h, self.stride_w },
            { self.pad_d, self.pad_h, self.pad_w },
            { self.dilation_d, self.dilation_h, self.dilation_w })
    else
        output = registry.call("fold2d", patches, out_h, out_w, self.stride_h, self.stride_w,
            self.pad_h, self.pad_w, self.dilation_h, self.dilation_w)
    end
    if self.groups > 1 then
        if rank == 3 then
            output = output:reshape({ self.groups, batch, out_d, out_h, out_w,
                self.out_channels / self.groups })
                :permute({ 2, 3, 4, 5, 1, 6 }):clone({ memory_format = "contiguous" })
                :reshape({ batch, out_d, out_h, out_w, self.out_channels })
        else
            output = output:reshape({ self.groups, batch, out_h, out_w, self.out_channels / self.groups })
                :permute({ 2, 3, 4, 1, 5 }):clone({ memory_format = "contiguous" })
                :reshape({ batch, out_h, out_w, self.out_channels })
        end
    end
    if bias_vector then output = output + bias_vector end
    if rank == 1 then output = output:reshape({ batch, out_w, self.out_channels }) end
    return output
end

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function forward(self, input, output_size)
    local weight, bias = self.weight, self.bias
    if weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
    if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    if input:dtype() == "bfloat16"
        and (input:device() == "cpu" or precision.get("autocast") == "float32") then
        return compute(self, input:cast("float32"), output_size, weight, bias):cast("bfloat16")
    end
    return storage_cast(compute(self, input, output_size, weight, bias), input)
end

local function make(rank, in_channels, out_channels, kernel, options)
    local name = rank == 1 and "ConvTranspose1d" or (rank == 2 and "ConvTranspose2d" or "ConvTranspose3d")
    assert(spatial.integer(in_channels, 1) and spatial.integer(out_channels, 1), name .. " channels must be positive integers")
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "output_padding" or key == "dilation"
            or key == "groups" or key == "bias" or key == "seed" or key == "device" or key == "dtype"
            or key == "weight",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    assert(options.bias == nil or type(options.bias) == "boolean" or tensor.state(options.bias) ~= nil,
        name .. " bias must be a boolean or tensor")
    local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
    local format = options.dtype
    if format == nil then
        local supplied = supplied_weight or supplied_bias
        format = supplied and supplied.buffer.dtype or "float32"
    end
    assert(format == "float32" or format == "bfloat16", name .. " dtype must be float32 or bfloat16")
    local target_device = binding.device(options.device, options.weight,
        type(options.bias) ~= "boolean" and options.bias or nil)
    local function dimensions(value, minimum, neutral, field)
        if rank == 3 then
            local triple = spatial.triple(value, minimum, name .. " " .. field)
            return triple[1], triple[2], triple[3]
        end
        if rank == 2 then return neutral, spatial.pair(value, minimum, name .. " " .. field) end
        assert(spatial.integer(value, minimum), "invalid " .. name .. " " .. field)
        return neutral, neutral, value
    end
    local kernel_d, kernel_h, kernel_w = dimensions(kernel, 1, 1, "kernel size")
    local stride_d, stride_h, stride_w = dimensions(options.stride == nil and 1 or options.stride, 1, 1, "stride")
    local pad_d, pad_h, pad_w = dimensions(options.padding == nil and 0 or options.padding, 0, 0, "padding")
    local dilation_d, dilation_h, dilation_w = dimensions(options.dilation == nil and 1 or options.dilation, 1, 1, "dilation")
    local extra_d, extra_h, extra_w = dimensions(options.output_padding == nil and 0 or options.output_padding, 0, 0, "output_padding")
    assert(extra_d < math.max(stride_d, dilation_d) and extra_h < math.max(stride_h, dilation_h)
        and extra_w < math.max(stride_w, dilation_w),
        name .. " output_padding must be smaller than stride or dilation on each axis")
    local groups = options.groups == nil and 1 or options.groups
    assert(spatial.integer(groups, 1), name .. " groups must be a positive integer")
    assert(in_channels % groups == 0 and out_channels % groups == 0, name .. " groups must divide both channel counts")

    local out_group = out_channels / groups
    local features = kernel_d * kernel_h * kernel_w * out_group
    assert(features * in_channels < 2^51, name .. " weights exceed the tensor allocation range")
    local weight_shape
    if rank == 1 then weight_shape = { in_channels, kernel_w, out_group }
    elseif rank == 2 then weight_shape = { in_channels, kernel_h, kernel_w, out_group }
    else weight_shape = { in_channels, kernel_d, kernel_h, kernel_w, out_group } end
    local weight
    if options.weight ~= nil then
        weight = binding.tensor(options.weight, weight_shape, target_device, format, name .. " weight")
    else
        local draw = options.seed == nil and math.random or random(options.seed)
        local weights, bound = {}, math.sqrt(6 / features)
        for i = 1, features * in_channels do weights[i] = (2 * draw() - 1) * bound end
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
            format, name .. " bias"))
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
    layer.spatial_rank, layer.name = rank, name
    layer.in_channels, layer.out_channels, layer.groups = in_channels, out_channels, groups
    layer.kernel_d, layer.kernel_h, layer.kernel_w = kernel_d, kernel_h, kernel_w
    layer.stride_d, layer.stride_h, layer.stride_w = stride_d, stride_h, stride_w
    layer.pad_d, layer.pad_h, layer.pad_w = pad_d, pad_h, pad_w
    layer.dilation_d, layer.dilation_h, layer.dilation_w = dilation_d, dilation_h, dilation_w
    layer.output_pad_d, layer.output_pad_h, layer.output_pad_w = extra_d, extra_h, extra_w
    return layer
end

return {
    ConvTranspose1d = function(...) return make(1, ...) end,
    ConvTranspose2d = function(...) return make(2, ...) end,
    ConvTranspose3d = function(...) return make(3, ...) end,
}
