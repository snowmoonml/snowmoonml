-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local lookup = require("snowmoon.backend.resize_lookup")
local registry = require("snowmoon.ops.registry")

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "resize2d " .. label .. " must be an exact integer")
    return value
end

registry.define{
    name = "resize_axis_lookup", arity = 1, parameters = 5, internal = true, scalars = true,
    boolean = true, integer = true, float64 = true, bfloat16 = true, float16 = true,
    shape = function(inputs, axis, size, mode, align_corners, kind)
        local shape = inputs[1].shape
        integer(axis, "axis", 1)
        assert(axis <= #shape, "resize2d axis is out of range")
        integer(size, "size", 1)
        assert(mode == "nearest" or mode == "bilinear", "resize2d mode must be 'nearest' or 'bilinear'")
        assert(type(align_corners) == "boolean", "resize2d align_corners must be a boolean")
        assert(kind == 0 or kind == 1 or kind == 2, "resize2d lookup kind is invalid")
        local extent = shape[axis]
        assert(extent > 0, "resize2d input spatial dimensions must be positive")
        local output_shape = {}
        for dimension = 1, #shape do output_shape[dimension] = dimension == axis and size or 1 end
        local format = extent < 2^31 and "int32" or "int64"
        if kind == 2 then
            format = inputs[1].buffer.dtype == "float64" and "float64" or "float32"
        end
        return { shape = output_shape, dtype = format, stop_gradient = true,
            extent = extent, size = size, mode = mode, align_corners = align_corners, kind = kind }
    end,
    forward = { cpu = lookup.forward, cuda = lookup.forward },
}
