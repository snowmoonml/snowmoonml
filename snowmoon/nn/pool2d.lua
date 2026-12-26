-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local spatial = require("snowmoon.nn.spatial")
local registry = require("snowmoon.ops.registry")

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function forward(self, input)
    if input:dtype() == "bfloat16" then
        return registry.call("pool2d", input:cast("float32"), self.kernel_h, self.kernel_w,
            self.stride_h, self.stride_w, self.pad_h, self.pad_w, self.maximum,
            self.include_padding, self.ceil_mode):cast("bfloat16")
    end
    return storage_cast(registry.call("pool2d", input, self.kernel_h, self.kernel_w, self.stride_h, self.stride_w,
        self.pad_h, self.pad_w, self.maximum, self.include_padding, self.ceil_mode), input)
end

local function constructor(maximum, name)
    return function(kernel, options)
        assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
        options = options or {}
        for key, value in pairs(options) do
            assert(key == "stride" or key == "padding" or key == "ceil_mode"
                or (not maximum and key == "count_include_pad" and type(value) == "boolean"),
                "invalid " .. name .. " option: " .. tostring(key))
        end
        assert(options.ceil_mode == nil or type(options.ceil_mode) == "boolean",
            name .. " ceil_mode must be a boolean")
        local kh, kw = spatial.pair(kernel, 1, name .. " kernel size")
        local sh, sw = spatial.pair(options.stride == nil and kernel or options.stride, 1, name .. " stride")
        local ph, pw = spatial.pair(options.padding == nil and 0 or options.padding, 0, name .. " padding")
        assert(ph <= math.floor(kh / 2) and pw <= math.floor(kw / 2), name .. " padding exceeds half the kernel size")
        assert(kh * kw < 2^53, name .. " kernel area exceeds exact integer range")
        local layer = Module(forward)
        layer.kernel_h, layer.kernel_w, layer.stride_h, layer.stride_w = kh, kw, sh, sw
        layer.pad_h, layer.pad_w, layer.maximum = ph, pw, maximum
        layer.include_padding = options.count_include_pad ~= false
        layer.ceil_mode = options.ceil_mode == true
        return layer
    end
end

return { MaxPool2d = constructor(true, "MaxPool2d"), AvgPool2d = constructor(false, "AvgPool2d") }
