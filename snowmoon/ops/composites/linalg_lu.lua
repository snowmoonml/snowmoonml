-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu_solve = require("snowmoon.backend.cpu.solve")
local layout = require("snowmoon.core.layout")
local movement = require("snowmoon.ops.composites.movement")
local order = require("snowmoon.ops.primitives.order")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local lu = {}
local op = registry.call

local function axis_iota(matrix, axis, format)
    local probe = matrix:select(axis, 1)
    local zeros = probe:eq(0) * 0
    local zero_rank = #tensor.state(zeros).shape
    return order.argsort(zeros, zero_rank):cast(format)
end

local function swap_rows(value, row_axis, rank, position, current_mask, pivot_mask)
    local current_row = value:select(row_axis, position)
    local pivot_row = (value * pivot_mask:unsqueeze(rank)):sum(row_axis, false)
    local current_expanded = current_row:unsqueeze(row_axis)
    local pivot_expanded = pivot_row:unsqueeze(row_axis)
    return value + (pivot_expanded - current_expanded) * current_mask:unsqueeze(rank)
        + (current_expanded - pivot_expanded) * pivot_mask:unsqueeze(rank)
end

function lu.factor(input)
    local state = assert(tensor.state(input), "linalg.lu expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64",
        "linalg.lu supports float32 and float64 tensors")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.lu expects a matrix with at least two dimensions")
    local rows, columns = shape[rank - 1], shape[rank]
    assert(rows > 0 and columns > 0, "linalg.lu expects a non-empty matrix")
    for axis = 1, rank - 2 do
        assert(shape[axis] > 0, "linalg.lu batch dimensions must be positive")
    end
    local row_axis, column_axis = rank - 1, rank
    local k = math.min(rows, columns)
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        local batch_shape = {}
        for axis = 1, rank - 2 do
            batch_shape[axis] = shape[axis]
            batches = batches * shape[axis]
        end
        local permutation_shape, lower_shape, upper_shape = {}, {}, {}
        for axis = 1, #batch_shape do
            permutation_shape[axis], lower_shape[axis], upper_shape[axis] = batch_shape[axis], batch_shape[axis], batch_shape[axis]
        end
        local p_index, l_index, u_index = #batch_shape + 1, #batch_shape + 1, #batch_shape + 1
        permutation_shape[p_index], permutation_shape[p_index + 1] = rows, rows
        lower_shape[l_index], lower_shape[l_index + 1] = rows, k
        upper_shape[u_index], upper_shape[u_index + 1] = k, columns
        local permutation = tensor.empty(permutation_shape, "cpu", format)
        local lower = tensor.empty(lower_shape, "cpu", format)
        local upper = tensor.empty(upper_shape, "cpu", format)
        if cpu_solve.lu(state, tensor.state(permutation), tensor.state(lower), tensor.state(upper),
            batches, rows, columns) then
            return permutation, lower, upper
        end
    end
    local work = input
    local iota_rows = axis_iota(work, column_axis, format)
    local iota_cols = axis_iota(work, row_axis, format)
    local permutation = iota_rows:unsqueeze(column_axis):eq(iota_rows:unsqueeze(row_axis)):cast(format)
    for position = 1, k do
        local active = iota_rows:ge(position)
        local column = work:select(column_axis, position)
        local masked = op("where", active, column:abs(), -math.huge)
        local pivot_id = op("argmax", masked, row_axis, true):cast(format)
        local current_mask = iota_rows:eq(position)
        local pivot_mask = iota_rows:eq(pivot_id)
        work = swap_rows(work, row_axis, rank, position, current_mask, pivot_mask)
        permutation = swap_rows(permutation, row_axis, rank, position, current_mask, pivot_mask)
        local pivot_row = work:select(row_axis, position)
        local pivot_value = pivot_row:select(column_axis - 1, position)
        if not capture.current() and not replay.current() then
            assert(pivot_value:abs():min():get() ~= 0, "linalg.lu matrix is singular")
        end
        local column_after = work:select(column_axis, position)
        local row_below = iota_rows:gt(position)
        local factors = op("where", row_below, column_after / pivot_value:unsqueeze(row_axis), 0)
        local col_below = iota_cols:gt(position)
        local pivot_tail = op("where", col_below, pivot_row, 0)
        work = work - factors:unsqueeze(column_axis) * pivot_tail:unsqueeze(row_axis)
        local replace_mask = row_below:cast(format):unsqueeze(column_axis)
            * iota_cols:eq(position):cast(format):unsqueeze(row_axis)
        local factor_column = factors:unsqueeze(column_axis)
            * iota_cols:eq(position):cast(format):unsqueeze(row_axis)
        work = work * (1 - replace_mask) + factor_column
    end
    local upper_raw = work:slice(row_axis, 1, k)
    local upper = movement.triu(upper_raw)
    local lower_raw = work:slice(column_axis, 1, k)
    local lower = movement.tril(lower_raw)
    local iota_k = iota_cols:slice(row_axis, 1, k)
    local identity = iota_rows:unsqueeze(column_axis):eq(iota_k:unsqueeze(row_axis))
    lower = op("where", identity, 1, lower)
    return permutation:transpose(row_axis, column_axis), lower, upper
end

return lu
