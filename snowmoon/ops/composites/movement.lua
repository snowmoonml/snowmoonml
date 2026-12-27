-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Composite tensor movement/indexing operations built from existing
-- slice/concat/reshape/expand/gather primitives so autograd, JIT capture, CPU,
-- and CUDA support follow the standard operator paths.

local concat = require("snowmoon.ops.primitives.concat").concat
local indexed = require("snowmoon.ops.primitives.indexed")
local pad = require("snowmoon.ops.primitives.pad")
local nonzero = require("snowmoon.ops.primitives.nonzero")
local cumsum = require("snowmoon.ops.primitives.reductions")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local capture = require("snowmoon.core.capture")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local movement = {}

local function check_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    return state
end

local function check_axis(axis, rank, name)
    layout.index(axis, rank, name .. " axis")
    return axis
end

local function dense_integer_array(values, name)
    assert(type(values) == "table" and getmetatable(values) == nil,
        name .. " must be a dense integer array")
    local count = 0
    for key in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key <= #values and key % 1 == 0,
            name .. " must be a dense integer array")
        count = count + 1
    end
    assert(count == #values, name .. " must be a dense integer array")
    for index = 1, #values do
        assert(type(values[index]) == "number" and values[index] == values[index]
            and values[index] % 1 == 0 and math.abs(values[index]) < 2^53,
            name .. " entries must be exact integers")
    end
    return values
end

local function roll_axis(input, shift, axis)
    local extent = input:shape()[axis]
    if extent == 0 then return input:clone() end
    local amount = shift % extent
    if amount < 0 then amount = amount + extent end
    if amount == 0 then return input:clone() end
    return concat({
        input:slice(axis, extent - amount + 1, extent),
        input:slice(axis, 1, extent - amount),
    }, axis)
end

local function normalize_axis(axis, rank)
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        return rank + axis + 1
    end
    return axis
end

function movement.roll(input, shift, axis)
    local state = check_tensor(input, "roll")
    local function scalar_shift(value)
        assert(type(value) == "number" and value == value and value % 1 == 0
            and math.abs(value) < 2^53, "roll shift must be an exact integer")
        return value
    end
    local rank = #state.shape
    if axis == nil then
        local amount = scalar_shift(shift)
        if rank == 0 then return input:clone() end
        local flat_shape = { input:numel() }
        local flat = input:contiguous():reshape(flat_shape)
        return roll_axis(flat, amount, 1):reshape(state.shape)
    end
    if type(axis) == "table" then
        local axes = dense_integer_array(axis, "roll axes")
        local shifts
        if type(shift) == "table" then
            shifts = dense_integer_array(shift, "roll shifts")
            assert(#shifts == #axes, "roll shifts and axes lengths differ")
        else
            scalar_shift(shift)
            shifts = {}
            for index = 1, #axes do shifts[index] = shift end
        end
        local result = input
        for index = 1, #axes do
            axes[index] = normalize_axis(axes[index], rank)
            check_axis(axes[index], rank, "roll")
            result = roll_axis(result, shifts[index], axes[index])
        end
        return result
    end
    axis = normalize_axis(axis, rank)
    check_axis(axis, rank, "roll")
    return roll_axis(input, scalar_shift(shift), axis)
end

function movement.flip(input, axes)
    local state = check_tensor(input, "flip")
    local rank = #state.shape
    local axis_list = {}
    if axes == nil then
        for axis = 1, rank do axis_list[axis] = axis end
    elseif type(axes) == "table" then
        local values = dense_integer_array(axes, "flip axes")
        for index = 1, #values do axis_list[index] = values[index] end
    else
        assert(type(axes) == "number" and axes % 1 == 0, "flip axes must be integer axes")
        axis_list[1] = axes
    end
    local result = input
    for _, axis in ipairs(axis_list) do
        axis = normalize_axis(axis, rank)
        check_axis(axis, rank, "flip")
        local extent = result:shape()[axis]
        if extent == 0 then
            result = result:clone()
        elseif extent > 1 then
            local parts = {}
            for index = extent, 1, -1 do parts[#parts + 1] = result:slice(axis, index, index) end
            result = concat(parts, axis)
        else
            result = result:clone()
        end
    end
    return result
end

function movement.fliplr(input)
    local state = check_tensor(input, "fliplr")
    assert(#state.shape >= 1, "fliplr expects a tensor with at least one dimension")
    return movement.flip(input, #state.shape)
end

function movement.flipud(input)
    local state = check_tensor(input, "flipud")
    assert(#state.shape >= 2, "flipud expects a tensor with at least two dimensions")
    return movement.flip(input, #state.shape - 1)
end

function movement.tile(input, repeats)
    local state = check_tensor(input, "tile")
    local rank = #state.shape
    local counts = {}
    if type(repeats) == "number" then
        assert(repeats >= 0 and repeats < 2^53 and repeats % 1 == 0,
            "tile repeats must be a non-negative exact integer")
        for axis = 1, rank do counts[axis] = repeats end
    else
        repeats = dense_integer_array(repeats, "tile repeats")
        assert(#repeats == rank, "tile repeats length must match input rank")
        for axis = 1, rank do
            assert(repeats[axis] >= 0 and repeats[axis] < 2^53, "tile repeats entries must be non-negative exact integers")
            counts[axis] = repeats[axis]
        end
    end
    local result = input
    for axis = 1, rank do
        local count = counts[axis]
        if count == 0 then return result:slice(axis, 1, 0) end
        if count > 1 then
            local parts = {}
            for index = 1, count do parts[index] = result end
            result = concat(parts, axis)
        end
    end
    return result
end

function movement.unbind(input, axis)
    local state = check_tensor(input, "unbind")
    local rank = #state.shape
    if axis == nil then axis = rank end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "unbind axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    check_axis(axis, rank, "unbind")
    local result = {}
    for index = 1, state.shape[axis] do result[index] = input:select(axis, index) end
    return result
end

function movement.cumprod(input, axis)
    local state = check_tensor(input, "cumprod")
    local rank = #state.shape
    if axis == nil then axis = rank end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "cumprod axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    check_axis(axis, rank, "cumprod")
    local extent = state.shape[axis]
    if extent <= 1 then return input:clone() end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local pieces, running = {}, nil
    for index = 1, extent do
        local part = value:slice(axis, index, index)
        running = running == nil and part or running * part
        pieces[index] = running
    end
    local result = concat(pieces, axis)
    return narrow and result:cast("bfloat16") or result
end

local function cumulative_extreme(name, input, axis, maximum)
    local state = check_tensor(input, name)
    local rank = #state.shape
    assert(rank >= 1, name .. " expects a tensor with at least one dimension")
    local kind = state.buffer.dtype
    assert(dtype.is_floating(kind), name .. " expects a floating-point tensor")
    if axis == nil then axis = rank end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        name .. " axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    check_axis(axis, rank, name)
    local extent = state.shape[axis]
    local device = state.buffer.device
    if extent <= 1 then
        local indices = extent == 1 and (input * 0 + 1):cast("int64") or input:cast("int64")
        return input:clone(), indices
    end
    local narrow = kind == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local value_pieces, index_pieces = {}, {}
    local running_values, running_indices
    for index = 1, extent do
        local part = value:slice(axis, index, index)
        local index_part = part * 0 + index
        if running_values == nil then
            running_values, running_indices = part, index_part
        else
            local mask = maximum and part:gt(running_values) or part:lt(running_values)
            running_values = registry.call("where", mask, part, running_values)
            running_indices = registry.call("where", mask, index_part, running_indices)
        end
        value_pieces[index] = running_values
        index_pieces[index] = running_indices
    end
    local values = concat(value_pieces, axis)
    if narrow then values = values:cast(kind) end
    local indices = concat(index_pieces, axis):cast("int64")
    return values, indices
end

function movement.cummax(input, axis)
    return cumulative_extreme("cummax", input, axis, true)
end

function movement.cummin(input, axis)
    return cumulative_extreme("cummin", input, axis, false)
end

function movement.rot90(input, k, dims)
    local state = check_tensor(input, "rot90")
    local rank = #state.shape
    if k == nil then k = 1 end
    assert(type(k) == "number" and k % 1 == 0 and math.abs(k) < 2^53,
        "rot90 k must be an exact integer")
    if dims == nil then
        assert(rank >= 2, "rot90 expects a tensor with at least two dimensions")
        dims = { rank - 1, rank }
    end
    local axes = dense_integer_array(dims, "rot90 dims")
    assert(#axes == 2, "rot90 dims must contain two distinct axes")
    local first, second = axes[1], axes[2]
    if first < 0 then first = rank + first + 1 end
    if second < 0 then second = rank + second + 1 end
    check_axis(first, rank, "rot90")
    check_axis(second, rank, "rot90")
    assert(first ~= second, "rot90 dims must contain two distinct axes")
    local turns = k % 4
    if turns == 0 then return input:clone() end
    local result = input
    for _ = 1, turns do
        result = movement.flip(result:transpose(first, second), first)
    end
    return result
end

local function triangular_indices(rows, columns, options, lower)
    local name = lower and "tril_indices" or "triu_indices"
    assert(type(rows) == "number" and rows >= 0 and rows < 2^53 and rows % 1 == 0,
        name .. " rows must be a non-negative exact integer")
    assert(type(columns) == "number" and columns >= 0 and columns < 2^53 and columns % 1 == 0,
        name .. " columns must be a non-negative exact integer")
    if options == nil then options = {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "offset" or key == "device" or key == "dtype", "unknown " .. name .. " option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset % 1 == 0 and math.abs(offset) < 2^53,
        name .. " offset must be an exact integer")
    local format = options.dtype == nil and "int64" or options.dtype
    assert(format == "int64" or format == "int32", name .. " dtype must be int32 or int64")
    local row_values, column_values = {}, {}
    for row = 1, rows do
        local first = lower and 1 or math.max(1, row + offset)
        local last = lower and math.min(columns, row + offset) or columns
        for column = first, last do
            row_values[#row_values + 1] = row
            column_values[#column_values + 1] = column
        end
    end
    local count = #row_values
    for index = 1, #column_values do row_values[#row_values + 1] = column_values[index] end
    return tensor.new(row_values, { 2, count }, { device = options.device, dtype = format })
end

function movement.tril_indices(rows, columns, options)
    return triangular_indices(rows, columns, options, true)
end

function movement.triu_indices(rows, columns, options)
    return triangular_indices(rows, columns, options, false)
end

function movement.cartesian_prod(...)
    local count = select("#", ...)
    assert(count >= 1, "cartesian_prod expects at least one tensor")
    local inputs, states = {}, {}
    for index = 1, count do
        local value = select(index, ...)
        local state = check_tensor(value, "cartesian_prod")
        assert(#state.shape == 1, "cartesian_prod inputs must be 1D tensors")
        if #inputs > 0 then
            assert(state.buffer.dtype == states[1].buffer.dtype and state.buffer.device == states[1].buffer.device,
                "cartesian_prod inputs must share dtype and device")
        end
        inputs[index], states[index] = value, state
    end
    local total = 1
    for index = 1, count do
        total = total * states[index].count
        assert(total < 2^51, "cartesian_prod output exceeds tensor allocation range")
    end
    local first = states[1]
    if total == 0 then
        return tensor.full({ 0, count }, 0, { device = first.buffer.device, dtype = first.buffer.dtype })
    end
    local left = 1
    local columns = {}
    for index = 1, count do
        local size = states[index].count
        local right = total / (left * size)
        columns[index] = inputs[index]:reshape({ 1, size, 1 }):expand({ left, size, right })
            :contiguous():reshape({ total, 1 })
        left = left * size
    end
    return #columns == 1 and columns[1] or concat(columns, 2)
end

function movement.bucketize(input, boundaries, options)
    check_tensor(input, "bucketize")
    check_tensor(boundaries, "bucketize")
    return movement.searchsorted(boundaries, input, options)
end

function movement.prod(input, axis, keepdim)
    local state = check_tensor(input, "prod")
    local rank = #state.shape
    if axis == nil then
        if rank == 0 then return input:clone() end
        local flat = input:contiguous():reshape({ input:numel() })
        local extent = flat:shape()[1]
        local value
        if extent == 0 then
            value = tensor.full({}, 1, { device = state.buffer.device, dtype = state.buffer.dtype })
        else
            local running = movement.cumprod(flat, 1)
            value = running:select(1, extent)
        end
        if keepdim then
            local shape = {}
            for dimension = 1, rank do shape[dimension] = 1 end
            return value:reshape(shape)
        end
        return value
    end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "prod axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    check_axis(axis, rank, "prod")
    local extent = state.shape[axis]
    local result
    if extent == 0 then
        local shape = layout.copy(state.shape)
        if not keepdim then table.remove(shape, axis) end
        if keepdim then shape[axis] = 1 end
        result = tensor.full(shape, 1, { device = state.buffer.device, dtype = state.buffer.dtype })
    else
        local running = movement.cumprod(input, axis)
        result = keepdim and running:slice(axis, extent, extent) or running:select(axis, extent)
    end
    return result
end

function movement.take(input, indices)
    local state = check_tensor(input, "take")
    local index_state = check_tensor(indices, "take")
    assert(index_state.buffer.dtype == "int32" or index_state.buffer.dtype == "int64",
        "take indices must be int32 or int64")
    assert(state.buffer.device == index_state.buffer.device, "take indices must be on the input device")
    local flat = input:contiguous():reshape({ state.count })
    local flat_indices = indices:contiguous():reshape({ index_state.count })
    local selected = indexed.gather(flat, 1, flat_indices)
    return selected:reshape(index_state.shape)
end

function movement.index_select(input, axis, indices)
    local state = check_tensor(input, "index_select")
    local index_state = check_tensor(indices, "index_select")
    local rank = #state.shape
    axis = normalize_axis(axis, rank)
    check_axis(axis, rank, "index_select")
    assert(#index_state.shape == 1, "index_select expects a 1D index tensor")
    assert(index_state.buffer.dtype == "int32" or index_state.buffer.dtype == "int64",
        "index_select indices must be int32 or int64")
    assert(index_state.buffer.device == state.buffer.device,
        "index_select indices must be on the input device")
    local count = index_state.shape[1]
    local result_shape = layout.copy(state.shape)
    result_shape[axis] = count
    local index_shape = {}
    for dimension = 1, rank do index_shape[dimension] = dimension == axis and count or 1 end
    local source_indices = indices:contiguous():reshape(index_shape)
    local expanded = source_indices:expand(result_shape)
    return indexed.gather(input, axis, expanded)
end

function movement.repeat_interleave(input, repeats, axis)
    local state = check_tensor(input, "repeat_interleave")
    assert(type(repeats) == "number" and repeats == repeats and repeats >= 0
        and repeats < 2^53 and repeats % 1 == 0,
        "repeat_interleave repeats must be a nonnegative exact integer")
    local rank = #state.shape
    local original_shape = layout.copy(state.shape)
    local source = input
    if axis == nil then
        if rank == 0 then return input:clone() end
        source = input:contiguous():reshape({ input:numel() })
        axis = 1
        rank = 1
    else
        axis = normalize_axis(axis, rank)
        check_axis(axis, rank, "repeat_interleave")
        source = input:contiguous()
    end
    local extent = source:shape()[axis]
    if extent == 0 or repeats == 0 then
        return source:slice(axis, 1, 0)
    end
    local inserted = {}
    for dimension = 1, rank do
        inserted[#inserted + 1] = source:shape()[dimension]
        if dimension == axis then inserted[#inserted + 1] = 1 end
    end
    local expanded_shape = layout.copy(inserted)
    expanded_shape[axis + 1] = repeats
    local value = source:reshape(inserted):expand(expanded_shape):contiguous()
    local result_shape = layout.copy(source:shape())
    result_shape[axis] = extent * repeats
    return value:reshape(result_shape)
end



function movement.masked_select(input, mask)
    local state = check_tensor(input, "masked_select")
    local mask_state = check_tensor(mask, "masked_select")
    assert(mask_state.buffer.dtype == "bool", "masked_select expects a boolean mask")
    assert(mask_state.buffer.device == state.buffer.device,
        "masked_select mask must be on the input device")
    local rank = #state.shape
    local mask_shape = mask_state.shape
    assert(#mask_shape <= rank, "masked_select mask rank exceeds input rank")
    if #mask_shape < rank then
        local padded = {}
        for dimension = 1, rank - #mask_shape do padded[#padded + 1] = 1 end
        for dimension = 1, #mask_shape do padded[#padded + 1] = mask_shape[dimension] end
        mask = mask:reshape(padded)
    end
    mask = mask:expand(state.shape)
    local flat = input:contiguous():reshape({ input:numel() })
    local coordinates = nonzero(mask)
    local count = coordinates:shape()[1]
    if count == 0 then
        return flat:slice(1, 1, 0)
    end
    if rank == 0 then
        return flat:slice(1, 1, 1):clone()
    end
    local rows = coordinates:to("cpu"):to_table()
    local flat_indices = {}
    for row_index = 1, count do
        local coordinate = rows[row_index]
        local offset = 1
        local stride = 1
        for dimension = rank, 1, -1 do
            local index = tonumber(coordinate[dimension])
            offset = offset + (index - 1) * stride
            stride = stride * state.shape[dimension]
        end
        flat_indices[row_index] = offset
    end
    local index_tensor = tensor.new_indices(flat_indices, { count },
        { dtype = "int64", device = state.buffer.device })
    return flat:gather(1, index_tensor)
end

local function triangular(input, diagonal, upper)
    local state = check_tensor(input, upper and "triu" or "tril")
    local rank = #state.shape
    assert(rank >= 2, (upper and "triu" or "tril") .. " expects a tensor with at least two dimensions")
    assert(type(diagonal) == "number" and diagonal == diagonal and diagonal % 1 == 0
        and math.abs(diagonal) < 2^53, (upper and "triu" or "tril") .. " diagonal must be an exact integer")
    local rows, columns = state.shape[rank - 1], state.shape[rank]
    if rows == 0 or columns == 0 then return input:clone() end
    local batch_size = 1
    for dimension = 1, rank - 2 do batch_size = batch_size * state.shape[dimension] end
    local source = input:contiguous():reshape({ batch_size, rows, columns })
    local fill_value = state.buffer.dtype == "bool" and false or 0
    local row_parts = {}
    for row = 1, rows do
        local row_slice = source:slice(2, row, row)
        local piece
        if not upper then
            local keep = math.max(0, math.min(columns, row + diagonal))
            if keep == 0 then
                piece = row_slice:slice(3, 1, 0):pad({ { 0, 0 }, { 0, 0 }, { 0, columns } }, { value = fill_value })
            elseif keep == columns then
                piece = row_slice
            else
                piece = row_slice:slice(3, 1, keep):pad({ { 0, 0 }, { 0, 0 }, { 0, columns - keep } },
                    { value = fill_value })
            end
        else
            local start = math.max(1, row + diagonal)
            if start > columns then
                piece = row_slice:slice(3, 1, 0):pad({ { 0, 0 }, { 0, 0 }, { columns, 0 } }, { value = fill_value })
            elseif start == 1 then
                piece = row_slice
            else
                piece = row_slice:slice(3, start, columns):pad({ { 0, 0 }, { 0, 0 }, { start - 1, 0 } },
                    { value = fill_value })
            end
        end
        row_parts[row] = piece
    end
    return concat(row_parts, 2):reshape(state.shape)
end

local function normalize_movement_axis(axis, rank, name)
    assert(type(axis) == "number" and axis == axis and axis % 1 == 0 and math.abs(axis) < 2^53,
        name .. " axes must be exact integers")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, name .. " axis is out of range")
    return axis
end

function movement.movedim(input, source, destination)
    local state = check_tensor(input, "movedim")
    local rank = #state.shape
    local sources, targets = source, destination
    if type(source) == "number" or type(destination) == "number" then
        assert(type(source) == "number" and type(destination) == "number",
            "movedim source and destination must both be axes or both be dense arrays")
        sources, targets = { source }, { destination }
    end
    sources = dense_integer_array(sources, "movedim source")
    targets = dense_integer_array(targets, "movedim destination")
    assert(#sources == #targets, "movedim source and destination lengths must match")
    if #sources == 0 then return input:clone() end
    local normalized_sources, normalized_targets = {}, {}
    local source_seen, target_seen = {}, {}
    for index = 1, #sources do
        local source_axis = normalize_movement_axis(sources[index], rank, "movedim source")
        local target_axis = normalize_movement_axis(targets[index], rank, "movedim destination")
        assert(not source_seen[source_axis], "movedim source axes must be unique")
        assert(not target_seen[target_axis], "movedim destination axes must be unique")
        source_seen[source_axis], target_seen[target_axis] = true, true
        normalized_sources[index], normalized_targets[index] = source_axis, target_axis
    end
    local order = {}
    for index = 1, #sources do order[normalized_targets[index]] = normalized_sources[index] end
    local remaining = {}
    for axis = 1, rank do
        if not source_seen[axis] then remaining[#remaining + 1] = axis end
    end
    local cursor = 1
    for axis = 1, rank do
        if order[axis] == nil then
            order[axis] = remaining[cursor]
            cursor = cursor + 1
        end
    end
    return input:permute(order)
end

movement.moveaxis = movement.movedim

function movement.swapaxes(input, first, second)
    check_tensor(input, "swapaxes")
    return input:transpose(first, second)
end

movement.swapdims = movement.swapaxes

function movement.tril(input, diagonal)
    if diagonal == nil then diagonal = 0 end
    return triangular(input, diagonal, false)
end

function movement.triu(input, diagonal)
    if diagonal == nil then diagonal = 0 end
    return triangular(input, diagonal, true)
end

local function meshgrid_inputs(...)
    local count = select("#", ...)
    if count == 0 then error("meshgrid expects at least one tensor", 2) end
    local args = { ... }
    local options = nil
    local last = args[count]
    if type(last) == "table" and tensor.state(last) == nil then
        options = last
        args[count] = nil
        count = count - 1
    end
    if count < 1 then error("meshgrid expects at least one tensor", 2) end
    local inputs = {}
    for index = 1, count do
        local state = check_tensor(args[index], "meshgrid")
        assert(#state.shape == 1, "meshgrid inputs must be 1D tensors")
        inputs[index] = args[index]
    end
    options = options or {}
    assert(type(options) == "table" and getmetatable(options) == nil, "meshgrid options must be a table")
    for key in pairs(options) do
        assert(key == "indexing", "unknown meshgrid option: " .. tostring(key))
    end
    local indexing = options.indexing == nil and "ij" or options.indexing
    assert(indexing == "ij" or indexing == "xy", "meshgrid indexing must be 'ij' or 'xy'")
    if indexing == "xy" and count < 2 then
        error("meshgrid indexing='xy' requires at least two inputs", 2)
    end
    return inputs, indexing
end

function movement.meshgrid(...)
    local inputs, indexing = meshgrid_inputs(...)
    local count = #inputs
    local grid_shape = {}
    for index = 1, count do grid_shape[#grid_shape + 1] = inputs[index]:shape()[1] end
    if indexing == "xy" then grid_shape[1], grid_shape[2] = grid_shape[2], grid_shape[1] end
    local outputs = {}
    for index = 1, count do
        local axis
        if indexing == "ij" then
            axis = index
        else
            if index == 1 then axis = 2 elseif index == 2 then axis = 1 else axis = index end
        end
        local source = inputs[index]:contiguous()
        local view_shape = {}
        for dimension = 1, count do view_shape[dimension] = dimension == axis and inputs[index]:shape()[1] or 1 end
        outputs[index] = source:reshape(view_shape):expand(grid_shape)
    end
    return unpack(outputs, 1, count)
end


function movement.searchsorted(sorted_sequence, values, options)
    local sequence_state = check_tensor(sorted_sequence, "searchsorted")
    local values_state = check_tensor(values, "searchsorted")
    assert(#sequence_state.shape == 1, "searchsorted expects a 1D sorted_sequence")
    assert(sequence_state.buffer.device == values_state.buffer.device,
        "searchsorted values must be on the sorted_sequence device")
    assert(sequence_state.buffer.dtype == values_state.buffer.dtype,
        "searchsorted values must have the same dtype as sorted_sequence")
    assert(options == nil or type(options) == "table", "searchsorted options must be a table")
    local side = "left"
    local sorter = nil
    for name, value in pairs(options or {}) do
        if name == "side" then
            assert(type(value) == "string" and (value == "left" or value == "right"),
                "searchsorted side must be 'left' or 'right'")
            side = value
        elseif name == "right" then
            assert(type(value) == "boolean", "searchsorted right must be a boolean")
            assert((options or {}).side == nil, "searchsorted side and right cannot be combined")
            side = value and "right" or "left"
        elseif name == "sorter" then
            sorter = value
        else
            error("unknown searchsorted option: " .. tostring(name))
        end
    end
    local sequence = sorted_sequence:contiguous()
    if sorter ~= nil then
        local sorter_state = check_tensor(sorter, "searchsorted sorter")
        assert(#sorter_state.shape == 1, "searchsorted sorter must be a 1D tensor")
        assert(sorter_state.buffer.dtype == "int32" or sorter_state.buffer.dtype == "int64",
            "searchsorted sorter must be int32 or int64")
        assert(sorter_state.buffer.device == sequence_state.buffer.device,
            "searchsorted sorter must be on the sorted_sequence device")
        assert(sorter_state.shape[1] == sequence_state.shape[1],
            "searchsorted sorter length must match sorted_sequence")
        sequence = movement.index_select(sequence, 1, sorter)
    end
    local lookup_dtype = sequence_state.buffer.dtype
    local compare_dtype = lookup_dtype
    if lookup_dtype == "bool" or dtype.is_integer(lookup_dtype) then
        local device = sequence_state.buffer.device
        compare_dtype = (device == "cpu" or device == "cuda") and "float64" or "float32"
        sequence = registry.call("cast", sequence, compare_dtype)
    end
    local value_shape = values_state.shape
    local rank = #value_shape
    local count = sequence:shape()[1]
    local sequence_shape = {}
    for dimension = 1, rank do sequence_shape[dimension] = 1 end
    sequence_shape[rank + 1] = count
    local compare_value_shape = {}
    for dimension = 1, rank do compare_value_shape[dimension] = value_shape[dimension] end
    compare_value_shape[rank + 1] = 1
    local sequence_view = sequence:reshape(sequence_shape)
    local values_view = values:contiguous()
    if compare_dtype ~= lookup_dtype then
        values_view = registry.call("cast", values_view, compare_dtype)
    end
    values_view = values_view:reshape(compare_value_shape)
    local operation = side == "left" and "lt" or "le"
    local mask = registry.call(operation, sequence_view, values_view)
    local counts = registry.call("cast", mask, "float64")
    counts = registry.call("sum", counts, rank + 1)
    return registry.call("cast", counts + 1, "int64")
end


function movement.one_hot(indices, num_classes, options)
    local state = check_tensor(indices, "one_hot")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        "one_hot indices must be int32 or int64")
    assert(type(num_classes) == "number" and num_classes == num_classes
        and num_classes >= 1 and num_classes < 2^53 and num_classes % 1 == 0,
        "one_hot num_classes must be a positive exact integer")
    assert(options == nil or type(options) == "table", "one_hot options must be a table")
    local output_dtype = "float32"
    for name, value in pairs(options or {}) do
        if name == "dtype" then
            output_dtype = dtype.resolve(value).name
        else
            error("unknown one_hot option: " .. tostring(name))
        end
    end
    local shape = layout.copy(state.shape)
    local rank = #shape
    local base_shape, output_shape = layout.copy(shape), layout.copy(shape)
    base_shape[rank + 1] = 1
    output_shape[rank + 1] = num_classes
    local float_indices = registry.call("cast", indices, "float64")
    local target = float_indices:reshape(base_shape):expand(output_shape)
    local seed = (float_indices * 0 + 1):reshape(base_shape):expand(output_shape)
    local classes = cumsum(seed, rank + 1)
    local mask = registry.call("eq", target, classes)
    return registry.call("cast", mask, output_dtype)
end

function movement.argwhere(input, options)
    return nonzero(input, options)
end

function movement.bincount(input, options)
    local state = check_tensor(input, "bincount")
    assert(#state.shape == 1, "bincount expects a 1D input tensor")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        "bincount input must be int32 or int64")
    assert(options == nil or type(options) == "table", "bincount options must be a table")
    local weights, minlength, fixed_length = nil, 0, nil
    for name, value in pairs(options or {}) do
        if name == "weights" then
            weights = value
        elseif name == "minlength" then
            minlength = value
        elseif name == "length" then
            fixed_length = value
        else
            error("unknown bincount option: " .. tostring(name))
        end
    end
    assert(type(minlength) == "number" and minlength == minlength
        and minlength >= 0 and minlength < 2^53 and minlength % 1 == 0,
        "bincount minlength must be a non-negative exact integer")
    if fixed_length ~= nil then
        assert(type(fixed_length) == "number" and fixed_length == fixed_length
            and fixed_length >= 0 and fixed_length < 2^53 and fixed_length % 1 == 0,
            "bincount length must be a non-negative exact integer")
        assert(minlength <= fixed_length, "bincount minlength must not exceed length")
    end
    local weight_state = weights ~= nil and check_tensor(weights, "bincount weights") or nil
    if weight_state ~= nil then
        assert(#weight_state.shape == 1 and weight_state.shape[1] == state.shape[1],
            "bincount weights must be a 1D tensor matching input")
        assert(weight_state.buffer.device == state.buffer.device,
            "bincount weights must be on the input device")
        assert(dtype.is_floating(weight_state.buffer.dtype),
            "bincount weights must be floating-point")
    end
    local function validate_host_values(limited)
        if capture.current() or replay.current() then return end
        local host_values = input:to("cpu"):to_table()
        for _, raw in ipairs(host_values) do
            local value = tonumber(raw)
            assert(value ~= nil and value == value and value % 1 == 0 and value >= 1,
                "bincount input values must be positive integers")
            assert(value < 2^53, "bincount input values exceed the supported index range")
            if limited ~= nil then
                assert(value <= limited, "bincount input values must be <= length")
            end
        end
    end
    if fixed_length ~= nil then
        validate_host_values(fixed_length)
        if fixed_length == 0 then
            if weights ~= nil then
                assert(state.shape[1] == 0, "bincount input values must be <= length")
                return weights:slice(1, 1, 0)
            end
            assert(state.shape[1] == 0, "bincount input values must be <= length")
            return input:cast("int64"):slice(1, 1, 0)
        end
        local function traceable_counts()
            if weights == nil then
                local mask = movement.one_hot(input, fixed_length, { dtype = "float64" })
                return registry.call("cast", registry.call("sum", mask, 1), "int64")
            end
            local weight_dtype = weight_state.buffer.dtype
            local format = weight_dtype == "float64" and "float64" or "float32"
            local mask = movement.one_hot(input, fixed_length, { dtype = format })
            local wide_weight = weights
            if wide_weight:dtype() ~= format then wide_weight = wide_weight:cast(format) end
            if not layout.is_contiguous(tensor.state(wide_weight)) then
                wide_weight = wide_weight:contiguous()
            end
            local weighted = mask * wide_weight:reshape({ state.shape[1], 1 })
            local result = registry.call("sum", weighted, 1)
            if result:dtype() ~= weight_dtype then result = result:cast(weight_dtype) end
            return result
        end
        return traceable_counts()
    end
    validate_host_values(nil)
    local host_values = input:to("cpu"):to_table()
    local maximum = 0
    for _, raw in ipairs(host_values) do
        local value = tonumber(raw)
        if value > maximum then maximum = value end
    end
    local length = math.max(maximum, minlength)
    if weights == nil then
        local counts = {}
        for bin = 1, length do counts[bin] = 0 end
        for _, raw in ipairs(host_values) do
            local value = tonumber(raw)
            counts[value] = counts[value] + 1
        end
        return tensor.new(counts, { length }, { device = state.buffer.device, dtype = "int64" })
    end
    if length == 0 then
        return weights * 0
    end
    local weight_dtype = weight_state.buffer.dtype
    if weight_dtype == "float16" then
        local base = tensor.full({ length }, 0, { device = state.buffer.device, dtype = "float32" })
        return indexed.scatter_add(base, 1, input, weights:cast("float32")):cast("float16")
    end
    local base = tensor.full({ length }, 0, { device = state.buffer.device, dtype = weight_dtype })
    return indexed.scatter_add(base, 1, input, weights)
end

return movement
