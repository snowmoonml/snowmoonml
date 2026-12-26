-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local pixel = {}

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function factor(value)
    assert(type(value) == "number" and value >= 1 and value < 2^51 and value % 1 == 0,
        "pixel shuffle factor must be a positive exact integer")
    return value
end

local function state(input, label)
    local current = assert(tensor.state(input), label .. " expects a tensor")
    assert(#current.shape == 4, label .. " expects a {batch, height, width, channels} tensor")
    assert(current.buffer.dtype == "float32" or current.buffer.dtype == "float64"
        or current.buffer.dtype == "bfloat16", label .. " supports float32, float64, and bfloat16 tensors")
    return current
end

function pixel.pixel_shuffle(input, upscale_factor)
    local current = state(input, "pixel_shuffle")
    local scale = factor(upscale_factor)
    local batch, height, width, channels = current.shape[1], current.shape[2], current.shape[3], current.shape[4]
    local area = scale * scale
    assert(channels % area == 0, "pixel_shuffle channels must be divisible by upscale_factor^2")
    local out_channels = channels / area
    local narrow = current.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local output = value:reshape({ batch, height, width, out_channels, scale, scale })
        :permute({ 1, 2, 5, 3, 6, 4 })
        :contiguous()
        :reshape({ batch, height * scale, width * scale, out_channels })
    if narrow then output = output:cast("bfloat16") end
    return storage_cast(output, input)
end

function pixel.pixel_unshuffle(input, downscale_factor)
    local current = state(input, "pixel_unshuffle")
    local scale = factor(downscale_factor)
    local batch, height, width, channels = current.shape[1], current.shape[2], current.shape[3], current.shape[4]
    assert(height % scale == 0 and width % scale == 0,
        "pixel_unshuffle height and width must be divisible by downscale_factor")
    local out_height, out_width = height / scale, width / scale
    local narrow = current.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local output = value:reshape({ batch, out_height, scale, out_width, scale, channels })
        :permute({ 1, 2, 4, 6, 3, 5 })
        :contiguous()
        :reshape({ batch, out_height, out_width, channels * scale * scale })
    if narrow then output = output:cast("bfloat16") end
    return storage_cast(output, input)
end

function pixel.PixelShuffle(upscale_factor)
    local scale = factor(upscale_factor)
    local layer = Module(function(_, input) return pixel.pixel_shuffle(input, scale) end)
    layer.upscale_factor = scale
    return layer
end

function pixel.channel_shuffle(input, groups)
    local current = assert(tensor.state(input), "channel_shuffle expects a tensor")
    assert(type(groups) == "number" and groups >= 1 and groups < 2^51 and groups % 1 == 0,
        "channel_shuffle groups must be a positive exact integer")
    assert(#current.shape >= 1, "channel_shuffle expects a nonempty shape")
    local rank = #current.shape
    local channels = current.shape[rank]
    assert(channels % groups == 0, "channel_shuffle channels must be divisible by groups")
    local narrow = current.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local first = {}
    for axis = 1, rank - 1 do first[#first + 1] = current.shape[axis] end
    first[#first + 1], first[#first + 2] = groups, channels / groups
    local order = {}
    for axis = 1, rank - 1 do order[#order + 1] = axis end
    order[#order + 1], order[#order + 2] = rank + 1, rank
    local output = value:reshape(first):permute(order):contiguous():reshape(current.shape)
    if narrow then output = output:cast("bfloat16") end
    return storage_cast(output, input)
end

function pixel.ChannelShuffle(groups)
    assert(type(groups) == "number" and groups >= 1 and groups < 2^51 and groups % 1 == 0,
        "ChannelShuffle groups must be a positive exact integer")
    local layer = Module(function(_, input) return pixel.channel_shuffle(input, groups) end)
    layer.groups = groups
    return layer
end

function pixel.PixelUnshuffle(downscale_factor)
    local scale = factor(downscale_factor)
    local layer = Module(function(_, input) return pixel.pixel_unshuffle(input, scale) end)
    layer.downscale_factor = scale
    return layer
end

return pixel
