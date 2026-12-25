-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local tensor = require("snowmoon.core.tensor")

local container = {}

function container.Unflatten(dim, unflattened_size)
    assert(type(dim) == "number" and dim >= 1 and dim < 2^53 and dim % 1 == 0,
        "Unflatten dim must be a positive exact integer")
    assert(type(unflattened_size) == "table", "Unflatten size must be a dense array of positive integers")
    local shape = {}
    for key, extent in pairs(unflattened_size) do
        assert(type(key) == "number" and key >= 1 and key <= #unflattened_size and key % 1 == 0,
            "Unflatten size must be a dense array")
        assert(type(extent) == "number" and extent >= 1 and extent < 2^53 and extent % 1 == 0,
            "Unflatten size entries must be positive exact integers")
        shape[key] = extent
    end
    assert(#shape > 0, "Unflatten size must be nonempty")
    local layer = Module(function(_, input)
        local current = assert(tensor.state(input), "Unflatten expects a tensor")
        assert(dim <= #current.shape, "Unflatten dim exceeds input rank")
        local extent = current.shape[dim]
        local product = 1
        for _, value in ipairs(shape) do product = product * value end
        assert(product == extent, "Unflatten size product must match input extent along dim")
        local output_shape = {}
        for axis = 1, dim - 1 do output_shape[#output_shape + 1] = current.shape[axis] end
        for _, value in ipairs(shape) do output_shape[#output_shape + 1] = value end
        for axis = dim + 1, #current.shape do output_shape[#output_shape + 1] = current.shape[axis] end
        return input:reshape(output_shape)
    end)
    layer.dim, layer.unflattened_size = dim, shape
    return layer
end

function container.Permute(axes)
    assert(type(axes) == "table", "Permute axes must be a dense array of positive integers")
    local copy = {}
    for key, axis in pairs(axes) do
        assert(type(key) == "number" and key >= 1 and key <= #axes and key % 1 == 0,
            "Permute axes must be a dense array")
        assert(type(axis) == "number" and axis >= 1 and axis < 2^53 and axis % 1 == 0,
            "Permute axes must contain positive exact integers")
        copy[key] = axis
    end
    assert(#copy > 0, "Permute axes must be nonempty")
    local layer = Module(function(_, input)
        local current = assert(tensor.state(input), "Permute expects a tensor")
        assert(#copy == #current.shape, "Permute axes length must match input rank")
        return input:permute(copy)
    end)
    layer.axes = copy
    return layer
end

function container.Reshape(shape)
    assert(type(shape) == "table", "Reshape shape must be a dense array of positive integers")
    local copy = {}
    for key, extent in pairs(shape) do
        assert(type(key) == "number" and key >= 1 and key <= #shape and key % 1 == 0,
            "Reshape shape must be a dense array")
        assert(type(extent) == "number" and extent >= 1 and extent < 2^53 and extent % 1 == 0,
            "Reshape shape entries must be positive exact integers")
        copy[key] = extent
    end
    assert(#copy > 0, "Reshape shape must be nonempty")
    local layer = Module(function(_, input)
        local current = assert(tensor.state(input), "Reshape expects a tensor")
        assert(current, "Reshape expects a tensor")
        return input:reshape(copy)
    end)
    layer.shape = copy
    return layer
end

return container
