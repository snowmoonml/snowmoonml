-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local pool3d = require("snowmoon.nn.pool3d")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

local pool1d = {}

local function expanded(self, input)
    local current = assert(tensor.state(input), self.name .. " expects a tensor")
    assert(#current.shape == 3, self.name .. " expects a {batch, time, channels} tensor")
    local output = self.inner(input:unsqueeze(2):unsqueeze(3))
    assert(output:shape()[4] > 0, self.name .. " output size would be non-positive")
    return output:squeeze(3):squeeze(2)
end

local function constructor(maximum, name)
    return function(kernel, options)
        assert(spatial.integer(kernel, 1), name .. " kernel size must be a positive exact integer")
        if options == nil then options = {} end
        assert(type(options) == "table", "expected " .. name .. " options table")
        for key in pairs(options) do
            assert(key == "stride" or key == "padding" or key == "ceil_mode"
                or (maximum and key == "dilation")
                or (not maximum and (key == "count_include_pad" or key == "divisor_override")),
                "unknown " .. name .. " option: " .. tostring(key))
        end
        local stride = options.stride == nil and kernel or options.stride
        local padding = options.padding == nil and 0 or options.padding
        local dilation = options.dilation == nil and 1 or options.dilation
        assert(spatial.integer(stride, 1), name .. " stride must be a positive exact integer")
        assert(spatial.integer(padding, 0), name .. " padding must be a non-negative exact integer")
        assert(spatial.integer(dilation, 1), name .. " dilation must be a positive exact integer")
        local settings = {
            stride = { 1, 1, stride }, padding = { 0, 0, padding },
            ceil_mode = options.ceil_mode,
        }
        if maximum then
            settings.dilation = { 1, 1, dilation }
        else
            settings.count_include_pad = options.count_include_pad
            settings.divisor_override = options.divisor_override
        end
        local inner = (maximum and pool3d.MaxPool3d or pool3d.AvgPool3d)({ 1, 1, kernel }, settings)
        local layer = Module(expanded)
        layer.inner, layer.name = inner, name
        layer.kernel_size, layer.stride, layer.padding = kernel, stride, padding
        layer.dilation, layer.ceil_mode = dilation, options.ceil_mode == true
        layer.count_include_pad = options.count_include_pad ~= false
        layer.divisor_override = options.divisor_override
        return layer
    end
end

local function adaptive(maximum, name)
    return function(output_size)
        local extent = output_size
        if type(output_size) == "table" then
            local count = 0
            for key, value in pairs(output_size) do
                assert(key == 1, name .. " output size must be a positive integer or one-element array")
                assert(spatial.integer(value, 1), name .. " output size must be a positive exact integer")
                extent, count = value, count + 1
            end
            assert(count == 1, name .. " output size must be a positive integer or one-element array")
        end
        assert(spatial.integer(extent, 1), name .. " output size must be a positive exact integer")
        local inner = (maximum and pool3d.AdaptiveMaxPool3d or pool3d.AdaptiveAvgPool3d)({ 1, 1, extent })
        local layer = Module(expanded)
        layer.inner, layer.name, layer.output_size = inner, name, extent
        return layer
    end
end

pool1d.MaxPool1d = constructor(true, "MaxPool1d")
pool1d.AvgPool1d = constructor(false, "AvgPool1d")
pool1d.AdaptiveMaxPool1d = adaptive(true, "AdaptiveMaxPool1d")
pool1d.AdaptiveAvgPool1d = adaptive(false, "AdaptiveAvgPool1d")

return pool1d
