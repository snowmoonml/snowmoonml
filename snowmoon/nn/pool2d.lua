-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local spatial = require("snowmoon.nn.spatial")
local registry = require("snowmoon.ops.registry")

local function forward(self, input)
    if input:dtype() == "bfloat16" then
        return registry.call("pool2d", input:cast("float32"), self.kernel_h, self.kernel_w,
            self.stride_h, self.stride_w, self.pad_h, self.pad_w, self.maximum,
            self.include_padding):cast("bfloat16")
    end
    return registry.call("pool2d", input, self.kernel_h, self.kernel_w, self.stride_h, self.stride_w,
        self.pad_h, self.pad_w, self.maximum, self.include_padding)
end

local function constructor(maximum, name)
    return function(kernel, options)
        assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
        options = options or {}
        for key, value in pairs(options) do
            assert(key == "stride" or key == "padding"
                or (not maximum and key == "count_include_pad" and type(value) == "boolean"),
                "invalid " .. name .. " option: " .. tostring(key))
        end
        local kh, kw = spatial.pair(kernel, 1, name .. " kernel size")
        local sh, sw = spatial.pair(options.stride == nil and kernel or options.stride, 1, name .. " stride")
        local ph, pw = spatial.pair(options.padding == nil and 0 or options.padding, 0, name .. " padding")
        assert(ph <= math.floor(kh / 2) and pw <= math.floor(kw / 2), name .. " padding exceeds half the kernel size")
        assert(kh * kw < 2^53, name .. " kernel area exceeds exact integer range")
        local layer = Module(forward)
        layer.kernel_h, layer.kernel_w, layer.stride_h, layer.stride_w = kh, kw, sh, sw
        layer.pad_h, layer.pad_w, layer.maximum = ph, pw, maximum
        layer.include_padding = options.count_include_pad ~= false
        return layer
    end
end

return { MaxPool2d = constructor(true, "MaxPool2d"), AvgPool2d = constructor(false, "AvgPool2d") }
