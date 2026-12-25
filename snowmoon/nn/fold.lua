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

return { Unfold2d = Unfold2d, Fold2d = Fold2d }
