-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local indexed = require("snowmoon.ops.primitives.indexed")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local indexing = {}

local function validate_source(input, axis, indices, source, name)
    local input_state = assert(tensor.state(input), name .. " expects an input tensor")
    local index_state = assert(tensor.state(indices), name .. " expects an index tensor")
    local source_state = source ~= nil and assert(tensor.state(source), name .. " expects a source tensor") or nil
    local rank = #input_state.shape
    assert(rank >= 1, name .. " expects a tensor with at least one dimension")
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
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
    return input_state, index_state, source_state, rank, axis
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
    local input_state, index_state, _, _, axis = validate_source(input, axis, indices, source, "index_add")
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
    local input_state, index_state, source_state, rank, axis = validate_source(input, axis, indices, source, "index_copy")
    local expanded = expanded_indices(indices, index_state, axis, rank, source_state.shape)
    return indexed.scatter(input, axis, expanded, source)
end

function indexing.index_copy_(input, axis, indices, source)
    local result = indexing.index_copy(input, axis, indices, source)
    return copy_back(input, result, "index_copy_")
end

local function fill_updates(input, input_state, index_state, axis, value)
    assert(type(value) == "number" or type(value) == "boolean", "index_fill value must be a scalar number or boolean")
    local count = index_state.shape[1]
    if count == 0 then return input:slice(axis, 1, 0) end
    local shape = layout.copy(input_state.shape)
    shape[axis] = count
    local template = input:slice(axis, 1, 1):expand(shape)
    local format = input_state.buffer.dtype
    if format == "bool" then
        assert(type(value) == "boolean" or value == 0 or value == 1,
            "fill value must be a number or a scalar matching the dtype")
        local wide = template:cast("float64")
        if value == true or value == 1 then
            return registry.call("cast", registry.call("eq", wide, wide), "bool")
        end
        return registry.call("cast", registry.call("lt", wide, wide), "bool")
    end
    assert(type(value) == "number", "fill value must be a number or a scalar matching the dtype")
    local working, converted = template, false
    if format ~= "float32" and format ~= "float64" then
        working, converted = template:cast("float64"), true
    end
    local mask = registry.call("cast", registry.call("eq", working, working), "bool")
    local updates = registry.call("where", mask, value, working)
    if converted then updates = updates:cast(format) end
    return updates
end

function indexing.index_fill(input, axis, indices, value)
    local input_state, index_state, _, _, axis = validate_source(input, axis, indices, nil, "index_fill")
    local rank = #input_state.shape
    local updates = fill_updates(input, input_state, index_state, axis, value)
    local expanded = expanded_indices(indices, index_state, axis, rank, updates:shape())
    return indexed.scatter(input, axis, expanded, updates)
end

function indexing.index_fill_(input, axis, indices, value)
    local result = indexing.index_fill(input, axis, indices, value)
    return copy_back(input, result, "index_fill_")
end

local function prefix_count(shape, stop)
    local count = 1
    for dimension = 1, stop do count = count * shape[dimension] end
    return count
end

local function linear_index(indices, input_state, depth, name)
    local index_state = assert(tensor.state(indices), name .. " expects an index tensor")
    assert(index_state.buffer.dtype == "int32" or index_state.buffer.dtype == "int64",
        name .. " indices must be int32 or int64")
    assert(index_state.buffer.device == input_state.buffer.device,
        name .. " indices must be on the input device")
    assert(#index_state.shape >= 1, name .. " indices must have at least one dimension")
    local index_rank = #index_state.shape
    local key_shape = {}
    for dimension = 1, index_rank - 1 do key_shape[dimension] = index_state.shape[dimension] end
    local count = prefix_count(index_state.shape, index_rank - 1)
    local linear
    local stride = 1
    local strides = {}
    for dimension = depth, 1, -1 do
        strides[dimension] = stride
        stride = stride * input_state.shape[dimension]
    end
    assert(stride < 2^53, name .. " input dimensions exceed exact index range")
    for dimension = 1, depth do
        local coordinate = indices:select(index_rank, dimension)
        if count > 0 and not capture.current() and not replay.current() then
            local values = coordinate:cast("float64")
            assert(values:min():get() >= 1 and values:max():get() <= input_state.shape[dimension],
                name .. " index out of range on axis " .. dimension)
        end
        local part = coordinate:cast("float64") - 1
        if strides[dimension] ~= 1 then part = part * strides[dimension] end
        linear = linear and (linear + part) or part
    end
    linear = linear + 1
    return linear:cast("int64"):contiguous():reshape({ count }), key_shape, count
end

local function nd_inputs(input, indices, name)
    local input_state = assert(tensor.state(input), name .. " expects an input tensor")
    local index_state = assert(tensor.state(indices), name .. " expects an index tensor")
    assert(index_state.buffer.dtype == "int32" or index_state.buffer.dtype == "int64",
        name .. " indices must be int32 or int64")
    assert(index_state.buffer.device == input_state.buffer.device,
        name .. " indices must be on the input device")
    assert(#index_state.shape >= 1, name .. " indices must have at least one dimension")
    local depth = index_state.shape[#index_state.shape]
    assert(depth >= 1 and depth <= #input_state.shape,
        name .. " index depth must be between 1 and the input rank")
    local key_shape = {}
    for dimension = 1, #index_state.shape - 1 do key_shape[dimension] = index_state.shape[dimension] end
    local rest_shape = {}
    for dimension = depth + 1, #input_state.shape do rest_shape[#rest_shape + 1] = input_state.shape[dimension] end
    return input_state, index_state, depth, key_shape, rest_shape
end

function indexing.gather_nd(input, indices)
    local input_state, _, depth, key_shape, rest_shape = nd_inputs(input, indices, "gather_nd")
    local linear, _, count = linear_index(indices, input_state, depth, "gather_nd")
    local head_count, rest_count = prefix_count(input_state.shape, depth), 1
    for _, extent in ipairs(rest_shape) do rest_count = rest_count * extent end
    local flat_input = input:contiguous():reshape({ head_count, rest_count })
    local expanded = linear:reshape({ count, 1 }):expand({ count, rest_count })
    local gathered = indexed.gather(flat_input, 1, expanded)
    local shape = {}
    for _, extent in ipairs(key_shape) do shape[#shape + 1] = extent end
    for _, extent in ipairs(rest_shape) do shape[#shape + 1] = extent end
    return gathered:reshape(shape)
end

function indexing.scatter_nd(input, indices, updates, options)
    local input_state, _, depth, key_shape, rest_shape = nd_inputs(input, indices, "scatter_nd")
    local update_state = assert(tensor.state(updates), "scatter_nd expects an updates tensor")
    local expected = {}
    for _, extent in ipairs(key_shape) do expected[#expected + 1] = extent end
    for _, extent in ipairs(rest_shape) do expected[#expected + 1] = extent end
    assert(#update_state.shape == #expected, "scatter_nd updates shape must match indices and input")
    for dimension = 1, #expected do
        assert(update_state.shape[dimension] == expected[dimension],
            "scatter_nd updates shape must match indices and input")
    end
    assert(update_state.buffer.dtype == input_state.buffer.dtype
        and update_state.buffer.device == input_state.buffer.device,
        "scatter_nd updates must share dtype and device with input")
    assert(options == nil or type(options) == "table", "scatter_nd options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "reduction", "unknown scatter_nd option: " .. tostring(key))
    end
    local reduction = options.reduction or "none"
    assert(reduction == "none" or reduction == "add", "scatter_nd reduction must be 'none' or 'add'")
    if reduction == "add" then
        assert(dtype.is_floating(input_state.buffer.dtype),
            "scatter_nd reduction 'add' requires a floating-point input")
    end
    local linear, _, count = linear_index(indices, input_state, depth, "scatter_nd")
    local head_count, rest_count = prefix_count(input_state.shape, depth), 1
    for _, extent in ipairs(rest_shape) do rest_count = rest_count * extent end
    local flat_input = input:contiguous():reshape({ head_count, rest_count }):transpose(1, 2):contiguous()
    local flat_updates = updates:contiguous():reshape({ count, rest_count }):transpose(1, 2):contiguous()
    local destinations = linear:reshape({ 1, count }):expand({ rest_count, count }):contiguous()
    local scattered
    if reduction == "add" then
        scattered = indexed.scatter_add(flat_input, 2, destinations, flat_updates)
    else
        scattered = indexed.scatter(flat_input, 2, destinations, flat_updates)
    end
    return scattered:transpose(1, 2):contiguous():reshape(input_state.shape)
end

return indexing
