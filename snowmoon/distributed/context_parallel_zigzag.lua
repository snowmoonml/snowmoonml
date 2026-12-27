-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Zigzag context-parallel time partitioning helpers. Rank r owns the two
-- equal halves r and (2 * size - 1 - r) packed consecutively along its local
-- time axis, balancing causal attention load across ranks.

local comparisons = require("snowmoon.ops.composites.comparisons")
local indexing_extra = require("snowmoon.ops.composites.indexing_extra")
local joining = require("snowmoon.ops.primitives.concat")
local movement = require("snowmoon.ops.composites.movement")
local shape_ops = require("snowmoon.ops.composites.shape")
local tensor = require("snowmoon.core.tensor")

local op = require("snowmoon.ops.registry").call
local zigzag = {}

function zigzag.positions(rank, size, time)
    local chunk = time / 2
    local result = {}
    for index = 1, chunk do result[#result + 1] = rank * chunk + index end
    local high = (2 * size - 1 - rank) * chunk + 1
    for index = 1, chunk do result[#result + 1] = high + index - 1 end
    return result
end

function zigzag.indices(rank, size, time)
    return tensor.new_indices(zigzag.positions(rank, size, time), { time },
        { device = "cuda", dtype = "int64" })
end

local function coordinate(indices, time, format, axis)
    local values = indices:cast(format):reshape({ time, 1 })
    if axis == 2 then values = indices:cast(format):reshape({ 1, time }) end
    return values
end

function zigzag.causal_mask(query_indices, key_indices, time, format)
    local query = coordinate(query_indices, time, format, 1)
    local key = coordinate(key_indices, time, format, 2)
    local allowed = op("cast", comparisons.le(key, query), format)
    return op("reshape", allowed, { 1, 1, 1, time, time })
end

function zigzag.scope_mask(query_indices, key_indices, time, window, sinks, format)
    local query = coordinate(query_indices, time, format, 1)
    local key = coordinate(key_indices, time, format, 2)
    local causal = op("cast", comparisons.le(key, query), format)
    local window_allowed = op("cast", comparisons.le(op("add", query, 1 - window), key), format)
    local allowed = op("mul", causal, window_allowed)
    if sinks > 0 then
        local sink_allowed = op("cast", comparisons.le(key, sinks), format)
        allowed = op("maximum", allowed, op("mul", causal, sink_allowed))
    end
    return op("reshape", allowed, { 1, 1, 1, time, time })
end

function zigzag.document_mask(global_ids, query_indices, key_indices, time, format)
    local batch = tensor.state(global_ids).shape[1]
    local query = shape_ops.contiguous(movement.index_select(global_ids, 2, query_indices))
        :reshape({ batch, time, 1 })
    local key = shape_ops.contiguous(movement.index_select(global_ids, 2, key_indices))
        :reshape({ batch, 1, time })
    local allowed = op("mul", comparisons.eq(query, key), comparisons.ne(query, 0))
    allowed = op("cast", allowed, format)
    return op("reshape", allowed, { batch, 1, 1, time, time })
end

function zigzag.user_mask_block(mask, query_indices, key_indices, time, format, kv_heads, groups)
    local state = tensor.state(mask)
    local left = movement.index_select(mask, 3, query_indices)
    local block = shape_ops.contiguous(movement.index_select(left, 4, key_indices))
    local allowed = op("cast", comparisons.eq(block, 0), format)
    if state.shape[2] == 1 then
        return op("reshape", allowed, { state.shape[1], 1, 1, time, time })
    end
    return op("reshape", allowed, { state.shape[1], kv_heads, groups, time, time })
end

function zigzag.user_bias_block(bias, query_indices, key_indices, time, kv_heads, groups)
    local state = tensor.state(bias)
    local left = movement.index_select(bias, 3, query_indices)
    local block = shape_ops.contiguous(movement.index_select(left, 4, key_indices))
    if state.shape[2] == 1 then
        return op("reshape", block, { state.shape[1], 1, 1, time, time })
    end
    return op("reshape", block, { state.shape[1], kv_heads, groups, time, time })
end

function zigzag.bias_gradient_block(bias_value, query_indices, key_indices, block_gradient, time)
    local template = op("mul", bias_value, 0)
    local columns = template:slice(4, 1, time)
    local rows = indexing_extra.index_add(columns, 3, query_indices, block_gradient)
    return indexing_extra.index_add(template, 4, key_indices, rows)
end

function zigzag.gather_blocks(blocks, batch, heads, size, local_time)
    local chunk = local_time / 2
    local depth = tensor.state(blocks).shape[5]
    local split = op("reshape", blocks, { size, batch, heads, 2, chunk, depth })
    local function half(index)
        local selected = op("reshape", shape_ops.contiguous(split:slice(4, index, index)),
            { size, batch, heads, chunk, depth })
        return shape_ops.contiguous(op("permute", selected, { 2, 3, 1, 4, 5 }))
    end
    local low = op("reshape", half(1), { batch, heads, size * chunk, depth })
    local high = shape_ops.contiguous(op("permute", movement.flip(half(2), 3), { 1, 2, 3, 4, 5 }))
    high = op("reshape", high, { batch, heads, size * chunk, depth })
    return joining.concat({ low, high }, 3)
end

function zigzag.rank_major_from_global(full, batch, heads, size, local_time)
    local total = size * local_time
    local depth = tensor.state(full).shape[4]
    local permutation = {}
    for rank = 0, size - 1 do
        for _, position in ipairs(zigzag.positions(rank, size, local_time)) do
            permutation[#permutation + 1] = position
        end
    end
    local index = tensor.new_indices(permutation, { total },
        { device = tensor.state(full).buffer.device, dtype = "int64" })
    local selected = shape_ops.contiguous(movement.index_select(full, 3, index))
    local grouped = op("reshape", selected, { batch, heads, size, local_time, depth })
    return shape_ops.contiguous(op("permute", grouped, { 3, 1, 2, 4, 5 }))
end

function zigzag.select_local_rows(full, rank, size, local_time)
    local index = zigzag.indices(rank, size, local_time)
    return shape_ops.contiguous(movement.index_select(shape_ops.contiguous(full), 3, index))
end

function zigzag.reorder_gathered(blocks, batch, size, local_time)
    local chunk = local_time / 2
    local split = op("reshape", blocks, { size, batch, 2, chunk })
    local low = op("reshape", shape_ops.contiguous(split:slice(3, 1, 1)), { size, batch, chunk })
    local high = op("reshape", shape_ops.contiguous(split:slice(3, 2, 2)), { size, batch, chunk })
    low = shape_ops.contiguous(op("permute", low, { 2, 1, 3 }))
    high = shape_ops.contiguous(op("permute", high, { 2, 1, 3 }))
    high = movement.flip(high, 2)
    low = op("reshape", low, { batch, size * chunk })
    high = op("reshape", high, { batch, size * chunk })
    return joining.concat({ low, high }, 2)
end

return zigzag
