-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local registry = require("snowmoon.ops.registry")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

local function settings(options, name)
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local stride_h, stride_w = spatial.pair(options.stride == nil and 1 or options.stride, 1, name .. " stride")
    local pad_h, pad_w = spatial.pair(options.padding == nil and 0 or options.padding, 0, name .. " padding")
    local dilation_h, dilation_w = spatial.pair(options.dilation == nil and 1 or options.dilation, 1, name .. " dilation")
    return stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w
end

local function unfold_forward(self, input)
    local state = assert(tensor.state(input), "Unfold2d expects a tensor")
    assert(#state.shape == 4, "Unfold2d expects a rank-4 input {batch, height, width, channels}")
    return registry.call("unfold2d", input, self.kernel_h, self.kernel_w, self.stride_h, self.stride_w,
        self.pad_h, self.pad_w, self.dilation_h, self.dilation_w)
end

local function fold_forward(self, input)
    local state = assert(tensor.state(input), "Fold2d expects a tensor")
    assert(#state.shape == 6, "Fold2d expects rank-6 unfolded patches")
    assert(state.shape[4] == self.kernel_h and state.shape[5] == self.kernel_w,
        "Fold2d patch kernel shape does not match the configured kernel size")
    return registry.call("fold2d", input, self.output_h, self.output_w,
        self.stride_h, self.stride_w, self.pad_h, self.pad_w, self.dilation_h, self.dilation_w)
end

local function Unfold2d(kernel_size, options)
    local kernel_h, kernel_w = spatial.pair(kernel_size, 1, "Unfold2d kernel size")
    local stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w = settings(options, "Unfold2d")
    local layer = Module(unfold_forward)
    layer.name = "Unfold2d"
    layer.kernel_h, layer.kernel_w = kernel_h, kernel_w
    layer.stride_h, layer.stride_w = stride_h, stride_w
    layer.pad_h, layer.pad_w = pad_h, pad_w
    layer.dilation_h, layer.dilation_w = dilation_h, dilation_w
    return layer
end

local function Fold2d(output_size, kernel_size, options)
    local output_h, output_w = spatial.pair(output_size, 1, "Fold2d output size")
    local kernel_h, kernel_w = spatial.pair(kernel_size, 1, "Fold2d kernel size")
    local stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w = settings(options, "Fold2d")
    local layer = Module(fold_forward)
    layer.name = "Fold2d"
    layer.output_h, layer.output_w = output_h, output_w
    layer.kernel_h, layer.kernel_w = kernel_h, kernel_w
    layer.stride_h, layer.stride_w = stride_h, stride_w
    layer.pad_h, layer.pad_w = pad_h, pad_w
    layer.dilation_h, layer.dilation_w = dilation_h, dilation_w
    return layer
end

local function settings1d(options, name)
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local stride = options.stride == nil and 1 or options.stride
    local padding = options.padding == nil and 0 or options.padding
    local dilation = options.dilation == nil and 1 or options.dilation
    assert(spatial.integer(stride, 1), name .. " stride must be a positive exact integer")
    assert(spatial.integer(padding, 0), name .. " padding must be a non-negative exact integer")
    assert(spatial.integer(dilation, 1), name .. " dilation must be a positive exact integer")
    return stride, padding, dilation
end

local function settings3d(options, name)
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local stride = spatial.triple(options.stride == nil and 1 or options.stride, 1, name .. " stride")
    local padding = spatial.triple(options.padding == nil and 0 or options.padding, 0, name .. " padding")
    local dilation = spatial.triple(options.dilation == nil and 1 or options.dilation, 1, name .. " dilation")
    return stride, padding, dilation
end

local function unfold1d_forward(self, input)
    local state = assert(tensor.state(input), "Unfold1d expects a tensor")
    assert(#state.shape == 3, "Unfold1d expects a rank-3 input {batch, time, channels}")
    return registry.call("unfold1d", input, self.kernel, self.stride, self.padding, self.dilation)
end

local function fold1d_forward(self, input)
    local state = assert(tensor.state(input), "Fold1d expects a tensor")
    assert(#state.shape == 4, "Fold1d expects rank-4 unfolded patches")
    assert(state.shape[3] == self.kernel, "Fold1d patch kernel shape does not match the configured kernel size")
    local patches = input:contiguous():reshape({ state.shape[1], 1, state.shape[2], 1, state.shape[3], state.shape[4] })
    local folded = registry.call("fold2d", patches, 1, self.output_time, 1, self.stride, 0, self.padding, 1, self.dilation)
    return folded:select(2, 1)
end

local function Unfold1d(kernel_size, options)
    assert(spatial.integer(kernel_size, 1), "Unfold1d kernel size must be a positive exact integer")
    local stride, padding, dilation = settings1d(options, "Unfold1d")
    local layer = Module(unfold1d_forward)
    layer.name, layer.kernel, layer.stride, layer.padding, layer.dilation =
        "Unfold1d", kernel_size, stride, padding, dilation
    return layer
end

local function Fold1d(output_time, kernel_size, options)
    assert(spatial.integer(output_time, 1), "Fold1d output size must be a positive exact integer")
    assert(spatial.integer(kernel_size, 1), "Fold1d kernel size must be a positive exact integer")
    local stride, padding, dilation = settings1d(options, "Fold1d")
    local layer = Module(fold1d_forward)
    layer.name, layer.output_time, layer.kernel, layer.stride, layer.padding, layer.dilation =
        "Fold1d", output_time, kernel_size, stride, padding, dilation
    return layer
end

local function unfold3d_forward(self, input)
    local state = assert(tensor.state(input), "Unfold3d expects a tensor")
    assert(#state.shape == 5, "Unfold3d expects a rank-5 input {batch, depth, height, width, channels}")
    return registry.call("unfold3d", input, self.kernel, self.stride, self.padding, self.dilation)
end

local function fold3d_forward(self, input)
    local state = assert(tensor.state(input), "Fold3d expects a tensor")
    assert(#state.shape == 8, "Fold3d expects rank-8 unfolded patches")
    assert(state.shape[5] == self.kernel[1] and state.shape[6] == self.kernel[2]
        and state.shape[7] == self.kernel[3],
        "Fold3d patch kernel shape does not match the configured kernel size")
    local shape = { state.shape[1], self.output_d, self.output_h, self.output_w, state.shape[8] }
    return registry.call("fold3d", input, shape, self.stride, self.padding, self.dilation)
end

local function Unfold3d(kernel_size, options)
    local kernel = spatial.triple(kernel_size, 1, "Unfold3d kernel size")
    local stride, padding, dilation = settings3d(options, "Unfold3d")
    local layer = Module(unfold3d_forward)
    layer.name, layer.kernel, layer.stride, layer.padding, layer.dilation =
        "Unfold3d", kernel, stride, padding, dilation
    return layer
end

local function Fold3d(output_size, kernel_size, options)
    local output = spatial.triple(output_size, 1, "Fold3d output size")
    local kernel = spatial.triple(kernel_size, 1, "Fold3d kernel size")
    local stride, padding, dilation = settings3d(options, "Fold3d")
    local layer = Module(fold3d_forward)
    layer.name, layer.output_d, layer.output_h, layer.output_w = "Fold3d", output[1], output[2], output[3]
    layer.kernel, layer.stride, layer.padding, layer.dilation = kernel, stride, padding, dilation
    return layer
end

return { Unfold1d = Unfold1d, Fold1d = Fold1d, Unfold2d = Unfold2d, Fold2d = Fold2d,
    Unfold3d = Unfold3d, Fold3d = Fold3d }
