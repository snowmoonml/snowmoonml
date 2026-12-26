-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local spatial = require("snowmoon.nn.spatial")

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function forward(self, input)
    if input:dtype() == "bfloat16" then
        return registry.call("pool3d", input:cast("float32"), self.kernel, self.stride, self.padding,
            self.dilation, self.maximum, self.ceil_mode, self.include_padding,
            self.divisor):cast("bfloat16")
    end
    return storage_cast(registry.call("pool3d", input, self.kernel, self.stride, self.padding, self.dilation,
        self.maximum, self.ceil_mode, self.include_padding, self.divisor), input)
end

local function constructor(maximum, name)
    return function(kernel, options)
        if options == nil then options = {} end
        assert(type(options) == "table", "expected " .. name .. " options table")
        for key in pairs(options) do
            assert(key == "stride" or key == "padding" or key == "ceil_mode"
                or (maximum and key == "dilation") or (not maximum and (key == "count_include_pad" or key == "divisor_override")),
                "unknown " .. name .. " option: " .. tostring(key))
        end
        kernel = spatial.triple(kernel, 1, name .. " kernel size")
        local stride = spatial.triple(options.stride == nil and kernel or options.stride, 1, name .. " stride")
        local padding = spatial.triple(options.padding == nil and 0 or options.padding, 0, name .. " padding")
        local dilation = spatial.triple(options.dilation == nil and 1 or options.dilation, 1, name .. " dilation")
        assert(options.ceil_mode == nil or type(options.ceil_mode) == "boolean", name .. " ceil_mode must be a boolean")
        assert(options.count_include_pad == nil or type(options.count_include_pad) == "boolean",
            name .. " count_include_pad must be a boolean")
        assert(options.divisor_override == nil or spatial.integer(options.divisor_override, 1),
            name .. " divisor_override must be a positive integer")
        for axis = 1, 3 do
            assert(padding[axis] <= math.floor(kernel[axis] / 2), name .. " padding exceeds half the kernel size")
        end
        assert(kernel[1] * kernel[2] * kernel[3] < 2^53, name .. " window size exceeds exact integer range")

        local layer = Module(forward)
        layer.kernel, layer.stride, layer.padding, layer.dilation = kernel, stride, padding, dilation
        layer.maximum, layer.ceil_mode = maximum, options.ceil_mode == true
        layer.include_padding, layer.divisor = options.count_include_pad ~= false, options.divisor_override
        return layer
    end
end

local function adaptive_forward(self, input)
    if input:dtype() == "bfloat16" then
        return adaptive_forward(self, input:cast("float32")):cast("bfloat16")
    end
    local shape, rank = input:shape(), self.spatial_rank
    assert(#shape == rank + 2, "adaptive pooling expects a batched channels-last tensor")
    local size = {}
    for axis = 1, rank do size[axis] = self.size[axis] or shape[axis + 1] end
    if rank == 2 then
        local volume = registry.call("stack_axis", input, 2)
        return storage_cast(registry.call("adaptive_pool3d", volume, { 1, size[1], size[2] },
            self.maximum):select(2, 1), input)
    end
    return storage_cast(registry.call("adaptive_pool3d", input, size, self.maximum), input)
end

local function adaptive(rank, maximum)
    return function(output_size)
        local size = {}
        if type(output_size) == "table" then
            for axis, extent in pairs(output_size) do
                layout.index(axis, rank, "adaptive pooling output axis")
                assert(spatial.integer(extent, 1), "adaptive pooling output size must be a positive integer")
                size[axis] = extent
            end
        else
            assert(spatial.integer(output_size, 1), "adaptive pooling output size must be a positive integer or table")
            for axis = 1, rank do size[axis] = output_size end
        end
        local layer = Module(adaptive_forward)
        layer.spatial_rank, layer.maximum, layer.size = rank, maximum, size
        return layer
    end
end

return {
    MaxPool3d = constructor(true, "MaxPool3d"), AvgPool3d = constructor(false, "AvgPool3d"),
    AdaptiveMaxPool2d = adaptive(2, true), AdaptiveAvgPool2d = adaptive(2, false),
    AdaptiveMaxPool3d = adaptive(3, true), AdaptiveAvgPool3d = adaptive(3, false),
}
