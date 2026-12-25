-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local indexed = require("snowmoon.ops.primitives.indexed")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local indexing = {}

local function validate_source(input, axis, indices, source, name)
    local input_state = assert(tensor.state(input), name .. " expects an input tensor")
    local index_state = assert(tensor.state(indices), name .. " expects an index tensor")
    local source_state = source ~= nil and assert(tensor.state(source), name .. " expects a source tensor") or nil
    local rank = #input_state.shape
    assert(rank >= 1, name .. " expects a tensor with at least one dimension")
    layout.index(axis, rank, name .. " axis")
    assert(#index_state.shape == 1, name .. " indices must be a 1D tensor")
    assert(index_state.buffer.dtype == "int32" or index_state.buffer.dtype == "int64",
        name .. " indices must be int32 or int64")
    assert(index_state.buffer.device == input_state.buffer.device,
        name .. " indices must be on the input device")
    if source_state ~= nil then
        assert(#source_state.shape == rank, name .. " source must match the input rank")
        assert(source_state.buffer.dtype == input_state.buffer.dtype
            and source_state.buffer.device == input_state.buffer.device,
            name .. " source must share dtype and device with the input")
        for dimension = 1, rank do
            local expected = dimension == axis and index_state.shape[1] or input_state.shape[dimension]
            assert(source_state.shape[dimension] == expected, name .. " source shape does not match input")
        end
    end
    return input_state, index_state, source_state, rank
end

local function expanded_indices(indices, index_state, axis, rank, target_shape)
    local view = {}
    for dimension = 1, rank do view[dimension] = dimension == axis and index_state.shape[1] or 1 end
    return indices:reshape(view):expand(target_shape)
end

local function copy_back(input, result, name)
    assert(tensor.state(input), name .. " expects a tensor")
    return input:copy_(result)
end

function indexing.index_add(input, axis, indices, source, options)
    local input_state, index_state = validate_source(input, axis, indices, source, "index_add")
    assert(options == nil or type(options) == "table", "index_add options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "alpha", "unknown index_add option: " .. tostring(key))
    end
    local alpha = options.alpha == nil and 1 or options.alpha
    assert(type(alpha) == "number" and alpha == alpha and math.abs(alpha) < math.huge,
        "index_add alpha must be finite")
    local source_state = tensor.state(source)
    local expanded = expanded_indices(indices, index_state, axis, #input_state.shape, source_state.shape)
    local values = alpha == 1 and source or source * alpha
    return indexed.scatter_add(input, axis, expanded, values)
end

function indexing.index_add_(input, axis, indices, source, options)
    local result = indexing.index_add(input, axis, indices, source, options)
    return copy_back(input, result, "index_add_")
end

function indexing.index_copy(input, axis, indices, source)
    local input_state, index_state, source_state, rank = validate_source(input, axis, indices, source, "index_copy")
    local expanded = expanded_indices(indices, index_state, axis, rank, source_state.shape)
    return indexed.scatter(input, axis, expanded, source)
end

function indexing.index_copy_(input, axis, indices, source)
    local result = indexing.index_copy(input, axis, indices, source)
    return copy_back(input, result, "index_copy_")
end

local function fill_updates(input_state, index_state, axis, rank, value)
    assert(type(value) == "number" or type(value) == "boolean", "index_fill value must be a scalar number or boolean")
    local shape = layout.copy(input_state.shape)
    shape[axis] = index_state.shape[1]
    return tensor.full(shape, value, { device = input_state.buffer.device, dtype = input_state.buffer.dtype })
end

function indexing.index_fill(input, axis, indices, value)
    local input_state, index_state = validate_source(input, axis, indices, nil, "index_fill")
    local rank = #input_state.shape
    local updates = fill_updates(input_state, index_state, axis, rank, value)
    local expanded = expanded_indices(indices, index_state, axis, rank, updates:shape())
    return indexed.scatter(input, axis, expanded, updates)
end

function indexing.index_fill_(input, axis, indices, value)
    local result = indexing.index_fill(input, axis, indices, value)
    return copy_back(input, result, "index_fill_")
end

return indexing
