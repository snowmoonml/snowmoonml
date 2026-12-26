-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local indexed = require("snowmoon.ops.primitives.indexed")
local lookup = require("snowmoon.ops.composites.resize_lookup")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local spatial = require("snowmoon.nn.spatial")
local tensor = require("snowmoon.core.tensor")

local function resize_axis(input, axis, size, mode, align_corners)
    local shape = input:shape()
    local extent = shape[axis]
    if extent == size then return input end
    if extent == 1 then
        shape[axis] = size
        return input:expand(shape)
    end

    local function table(kind)
        return registry.call("resize_axis_lookup", input, axis, size, mode, align_corners == true, kind)
    end
    local left = indexed.take_along_axis(input, axis, table(0))
    if mode == "nearest" then return left end
    local right = indexed.take_along_axis(input, axis, table(1))
    local weight = table(2)
    local blended = left * (1 - weight) + right * weight
    return registry.call("where", weight, blended, left)
end

return function(input, size, options)
    local state = tensor.state(input)
    local rank = state and #state.shape
    assert(rank == 3 or rank == 4, "resize2d expects [height, width, channels] or [batch, height, width, channels]")
    assert(type(size) == "table", "resize2d size expects a height and width pair")
    local height, width = spatial.pair(size, 1, "resize2d size")
    assert(state.shape[rank - 2] > 0 and state.shape[rank - 1] > 0, "resize2d input spatial dimensions must be positive")
    assert(options == nil or type(options) == "table", "resize2d options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "mode" or key == "align_corners", "unknown resize2d option: " .. tostring(key))
    end
    local mode = options.mode == nil and "bilinear" or options.mode
    assert(mode == "bilinear" or mode == "nearest", "resize2d mode must be 'bilinear' or 'nearest'")
    assert(options.align_corners == nil or (mode == "bilinear" and type(options.align_corners) == "boolean"),
        "resize2d align_corners is a boolean option for bilinear mode")
    local format = state.buffer.dtype
    assert(mode == "nearest" or format == "float32" or format == "float64" or format == "bfloat16",
        "bilinear resize2d requires float32, float64, or bfloat16 input")
    local narrow = mode == "bilinear" and format == "bfloat16"
    if narrow then input = input:cast("float32") end
    local output = resize_axis(input, rank - 1, width, mode, options.align_corners)
    output = resize_axis(output, rank - 2, height, mode, options.align_corners)
    if narrow then return output:cast("bfloat16") end
    local storage = precision.activation_storage(state.buffer.device, format,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end
