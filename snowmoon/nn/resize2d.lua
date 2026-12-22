-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local indexed = require("snowmoon.ops.primitives.indexed")
local registry = require("snowmoon.ops.registry")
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

    local index_shape = {}
    for dimension = 1, #shape do index_shape[dimension] = dimension == axis and size or 1 end
    local device = input:device()
    local lower, upper, weights = {}, {}, {}
    for i = 0, size - 1 do
        if mode == "nearest" then
            lower[i + 1] = math.min(extent - 1, math.floor((i + 0.5) * extent / size)) + 1
        else
            local coordinate
            if align_corners then
                coordinate = size == 1 and 0 or i * (extent - 1) / (size - 1)
            else
                coordinate = (i + 0.5) * extent / size - 0.5
            end
            coordinate = math.max(0, math.min(extent - 1, coordinate))
            local first = math.floor(coordinate)
            lower[i + 1], upper[i + 1], weights[i + 1] = first + 1, math.min(first + 1, extent - 1) + 1, coordinate - first
        end
    end
    local index_dtype = extent < 2^31 and "int32" or "int64"
    local index_options = { device = device, dtype = index_dtype }
    local left = indexed.take_along_axis(input, axis, tensor.new_indices(lower, index_shape, index_options))
    if mode == "nearest" then return left end
    local right = indexed.take_along_axis(input, axis, tensor.new_indices(upper, index_shape, index_options))
    local weight = tensor.new(weights, index_shape, { device = device })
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
    assert(mode == "nearest" or format == "float32" or format == "bfloat16",
        "bilinear resize2d requires float32 or bfloat16 input")
    local narrow = mode == "bilinear" and format == "bfloat16"
    if narrow then input = input:cast("float32") end
    local output = resize_axis(input, rank - 1, width, mode, options.align_corners)
    output = resize_axis(output, rank - 2, height, mode, options.align_corners)
    return narrow and output:cast("bfloat16") or output
end
