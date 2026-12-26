-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

local lp_pool = {}

local function settings(norm_type, kernel, options, rank, name)
    assert(type(norm_type) == "number" and norm_type == norm_type and norm_type ~= 0
        and (math.abs(norm_type) < math.huge or norm_type == math.huge or norm_type == -math.huge),
        name .. " norm_type must be a non-zero finite number or +/-inf")
    if options == nil then options = {} end
    assert(type(options) == "table", "expected " .. name .. " options table")
    for key in pairs(options) do
        assert(key == "stride" or key == "ceil_mode", "unknown " .. name .. " option: " .. tostring(key))
    end
    local ceil_mode = options.ceil_mode
    if ceil_mode == nil then ceil_mode = false end
    assert(type(ceil_mode) == "boolean", name .. " ceil_mode must be a boolean")
    local normalized_kernel
    if rank == 1 then
        assert(spatial.integer(kernel, 1), name .. " kernel size must be a positive exact integer")
        normalized_kernel = kernel
    elseif rank == 2 then
        local kh, kw = spatial.pair(kernel, 1, name .. " kernel size")
        normalized_kernel = { kh, kw }
    else
        normalized_kernel = spatial.triple(kernel, 1, name .. " kernel size")
    end
    local stride = options.stride
    local normalized_stride
    if rank == 1 then
        if stride == nil then stride = normalized_kernel end
        assert(spatial.integer(stride, 1), name .. " stride must be a positive exact integer")
        normalized_stride = stride
    elseif rank == 2 then
        if stride == nil then stride = normalized_kernel end
        local sh, sw = spatial.pair(stride, 1, name .. " stride")
        normalized_stride = { sh, sw }
    else
        if stride == nil then stride = normalized_kernel end
        normalized_stride = spatial.triple(stride, 1, name .. " stride")
    end
    return normalized_kernel, normalized_stride, ceil_mode
end

local function pooled(values, rank, kernel, stride, ceil_mode, maximum)
    if rank == 1 then
        local expanded = values:unsqueeze(2):unsqueeze(3)
        local result = registry.call("pool3d", expanded, { 1, 1, kernel }, { 1, 1, stride },
            { 0, 0, 0 }, { 1, 1, 1 }, maximum, ceil_mode, true, nil)
        return result:squeeze(3):squeeze(2)
    elseif rank == 2 then
        return registry.call("pool2d", values, kernel[1], kernel[2], stride[1], stride[2],
            0, 0, maximum, true, ceil_mode)
    end
    return registry.call("pool3d", values, kernel, stride, { 0, 0, 0 }, { 1, 1, 1 },
        maximum, ceil_mode, true, nil)
end

local function apply(input, norm_type, kernel, stride, ceil_mode, rank, name)
    local state = assert(tensor.state(input), name .. " expects a tensor")
    assert(#state.shape == rank + 2, name .. " expects a batched channels-last tensor of rank " .. (rank + 2))
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " supports float32, float64, and bfloat16 tensors")
    local narrow = format == "bfloat16"
    local wide = narrow and input:cast("float32") or input
    local area
    if rank == 1 then
        area = kernel
    elseif rank == 2 then
        area = kernel[1] * kernel[2]
    else
        area = kernel[1] * kernel[2] * kernel[3]
    end
    local result
    if norm_type == math.huge then
        result = pooled(registry.call("abs", wide), rank, kernel, stride, ceil_mode, true)
    elseif norm_type == -math.huge then
        local negative = registry.call("neg", registry.call("abs", wide))
        result = registry.call("neg", pooled(negative, rank, kernel, stride, ceil_mode, true))
    else
        local powered = registry.call("pow", wide, norm_type)
        local averaged = pooled(powered, rank, kernel, stride, ceil_mode, false)
        local sign = registry.call("where", registry.call("lt", averaged, 0), -1,
            registry.call("where", registry.call("lt", 0, averaged), 1, 0))
        local magnitude = registry.call("abs", averaged)
        local relu_magnitude = registry.call("where", registry.call("lt", magnitude, 0), 0, magnitude)
        local signed = registry.call("mul", sign, relu_magnitude)
        result = registry.call("pow", registry.call("mul", signed, area), 1 / norm_type)
    end
    if narrow then return result:cast("bfloat16") end
    local storage = precision.activation_storage(state.buffer.device, format,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and result:cast(storage) or result
end

local function forward(self, input)
    return apply(input, self.norm_type, self.kernel_size, self.stride, self.ceil_mode, self.rank, self.name)
end

local function constructor(rank, name)
    return function(norm_type, kernel, options)
        local normalized_kernel, normalized_stride, ceil_mode = settings(norm_type, kernel, options, rank, name)
        local layer = Module(forward)
        layer.name, layer.rank, layer.norm_type = name, rank, norm_type
        layer.kernel_size, layer.stride, layer.ceil_mode = normalized_kernel, normalized_stride, ceil_mode
        return layer
    end
end

lp_pool.LPPool1d = constructor(1, "LPPool1d")
lp_pool.LPPool2d = constructor(2, "LPPool2d")
lp_pool.LPPool3d = constructor(3, "LPPool3d")

local function functional(rank, name)
    return function(input, norm_type, kernel, options)
        local normalized_kernel, normalized_stride, ceil_mode = settings(norm_type, kernel, options, rank, name)
        return apply(input, norm_type, normalized_kernel, normalized_stride, ceil_mode, rank, name)
    end
end

lp_pool.lp_pool1d = functional(1, "lp_pool1d")
lp_pool.lp_pool2d = functional(2, "lp_pool2d")
lp_pool.lp_pool3d = functional(3, "lp_pool3d")

return lp_pool
