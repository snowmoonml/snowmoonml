-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu_cholesky = require("snowmoon.backend.cpu.cholesky")
local cpu_lstsq = require("snowmoon.backend.cpu.lstsq")
local cpu_pinv = require("snowmoon.backend.cpu.pinv")
local cpu_solve = require("snowmoon.backend.cpu.solve")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local direct = {}

local function batches_of(batch_shape)
    local batches = 1
    for index = 1, #batch_shape do batches = batches * batch_shape[index] end
    return batches
end

local function broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    if batches <= 1 then return nil end
    local batch_rank, rhs_rank = #batch_shape, #rhs_batch_shape
    local map = {}
    for index = 0, batches - 1 do
        local coordinates, rest = {}, index
        for axis = batch_rank, 1, -1 do
            coordinates[axis] = rest % batch_shape[axis]
            rest = math.floor(rest / batch_shape[axis])
        end
        local rhs_index = 0
        for axis = 1, rhs_rank do
            local matrix_axis = batch_rank - rhs_rank + axis
            local coordinate = rhs_batch_shape[axis] == 1 and 0 or coordinates[matrix_axis]
            rhs_index = rhs_index * rhs_batch_shape[axis] + coordinate
        end
        map[index + 1] = rhs_index
    end
    return map
end

function direct.lstsq(input, right_hand_side, state, rows, columns, batch_shape, vector, refine, options)
    local rhs_state = tensor.state(right_hand_side)
    if (options ~= nil and (type(options) ~= "table" or next(options) ~= nil))
        or rows < columns or state.buffer.device ~= "cpu" or not rhs_state
        or rhs_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(state) or not layout.is_contiguous(rhs_state)
        or state.buffer.dtype ~= rhs_state.buffer.dtype
        or capture.current() or replay.current()
        or registry.tracked(input) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = rhs_state.shape
    local core = vector and 1 or 2
    if #shape < core then return nil end
    local rhs_batch_rank = #shape - core
    if rhs_batch_rank > #batch_shape then return nil end
    local width = 1
    if vector then
        if shape[#shape] ~= rows then return nil end
    else
        if shape[#shape - 1] ~= rows then return nil end
        width = shape[#shape]
    end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = shape[axis] end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (#batch_shape - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local batches = batches_of(batch_shape)
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local output_shape, output_width = {}, 1
    for index = 1, #batch_shape do output_shape[index] = batch_shape[index] end
    output_shape[#output_shape + 1] = columns
    if not vector then
        output_width = width
        output_shape[#output_shape + 1] = width
    end
    local solution = tensor.empty(output_shape, "cpu", state.buffer.dtype)
    if cpu_lstsq.run(state, rhs_state, tensor.state(solution), batches,
        rows, columns, output_width, refine, batch_map) then
        return solution
    end
end

function direct.pinv(input, state, input_rows, input_columns, batch_shape, relative, atol, svd_options, hermitian)
    if hermitian or svd_options.sweeps ~= nil or svd_options.tol ~= nil
        or state.buffer.device ~= "cpu" or not layout.is_contiguous(state)
        or capture.current() or replay.current()
        or registry.tracked(input) or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = {}
    for index = 1, #batch_shape do shape[index] = batch_shape[index] end
    shape[#shape + 1], shape[#shape + 2] = input_columns, input_rows
    local result = tensor.empty(shape, "cpu", state.buffer.dtype)
    if cpu_pinv.run(state, tensor.state(result), batches_of(batch_shape),
        input_rows, input_columns, relative, atol) then
        return result
    end
end

function direct.cholesky_inverse(factor, state, n, batch_shape, upper)
    if state.buffer.device ~= "cpu" or not layout.is_contiguous(state)
        or capture.current() or replay.current()
        or registry.tracked(factor) or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = {}
    for index = 1, #batch_shape do shape[index] = batch_shape[index] end
    shape[#shape + 1], shape[#shape + 2] = n, n
    local result = tensor.empty(shape, "cpu", state.buffer.dtype)
    if cpu_cholesky.inverse(state, tensor.state(result), batches_of(batch_shape), n, upper) then
        return result
    end
end


function direct.solve(matrix, right_hand_side, state, rhs_state, n, batch_shape, vector, width,
    expanded, refine, name)
    local right_state = tensor.state(right_hand_side)
    if state.buffer.device ~= "cpu" or not right_state or right_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(state) or not layout.is_contiguous(right_state)
        or state.buffer.dtype ~= right_state.buffer.dtype
        or capture.current() or replay.current()
        or registry.tracked(matrix) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = right_state.shape
    local core = vector and 1 or 2
    if #shape < core then return nil end
    local rhs_batch_rank = #shape - core
    if rhs_batch_rank > #batch_shape then return nil end
    if vector then
        if shape[#shape] ~= n then return nil end
    elseif shape[#shape - 1] ~= n or shape[#shape] ~= width then return nil end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = shape[axis] end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (#batch_shape - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local batches = batches_of(batch_shape)
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local shape_out, width_out = {}, 1
    for index = 1, #batch_shape do shape_out[index] = batch_shape[index] end
    shape_out[#shape_out + 1] = n
    if not vector then
        width_out = width
        shape_out[#shape_out + 1] = width_out
    end
    local result = tensor.empty(shape_out, "cpu", state.buffer.dtype)
    if cpu_solve.solve_refined(state, right_state, tensor.state(result), batches,
        n, width_out, name, refine, batch_map) then
        return result
    end
end

function direct.solve_triangular_left(matrix, right_hand_side, matrix_state, n, batch_shape,
    vector, width, upper, unit)
    local rhs_state = tensor.state(right_hand_side)
    if not rhs_state or matrix_state.buffer.device ~= "cpu" or rhs_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(matrix_state) or not layout.is_contiguous(rhs_state)
        or matrix_state.buffer.dtype ~= rhs_state.buffer.dtype
        or capture.current() or replay.current()
        or registry.tracked(matrix) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local rhs_batch_rank = #rhs_state.shape - (vector and 1 or 2)
    if rhs_batch_rank < 0 or rhs_batch_rank > #batch_shape then return nil end
    if vector then
        if rhs_state.shape[#rhs_state.shape] ~= n then return nil end
    else
        if rhs_state.shape[#rhs_state.shape - 1] ~= n then return nil end
    end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = rhs_state.shape[axis] end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (#batch_shape - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local batches = batches_of(batch_shape)
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local shape = {}
    for index = 1, #batch_shape do shape[index] = batch_shape[index] end
    shape[#shape + 1] = n
    if not vector then shape[#shape + 1] = width end
    local result = tensor.empty(shape, "cpu", matrix_state.buffer.dtype)
    if cpu_solve.triangular(matrix_state, rhs_state, tensor.state(result), batches, n, width,
        "linalg.solve_triangular", upper, unit, batch_map) then
        return result
    end
end

function direct.lu_solve(permutation, lower, upper, right_hand_side, p_state, l_state, u_state,
    n, batch_shape, vector, transpose)
    local rhs_state = tensor.state(right_hand_side)
    if not rhs_state or p_state.buffer.device ~= "cpu" or l_state.buffer.device ~= "cpu"
        or u_state.buffer.device ~= "cpu" or rhs_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(p_state) or not layout.is_contiguous(l_state)
        or not layout.is_contiguous(u_state) or not layout.is_contiguous(rhs_state)
        or p_state.buffer.dtype ~= l_state.buffer.dtype or p_state.buffer.dtype ~= u_state.buffer.dtype
        or p_state.buffer.dtype ~= rhs_state.buffer.dtype
        or capture.current() or replay.current()
        or registry.tracked(permutation) or registry.tracked(lower) or registry.tracked(upper)
        or registry.tracked(right_hand_side) or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local batch_rank_rhs = #rhs_state.shape
    local core = vector and 1 or 2
    if batch_rank_rhs < core then return nil end
    local rhs_batch_rank = batch_rank_rhs - core
    if rhs_batch_rank > #batch_shape then return nil end
    if vector then
        if rhs_state.shape[#rhs_state.shape] ~= n then return nil end
    else
        if rhs_state.shape[batch_rank_rhs - 1] ~= n then return nil end
    end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = rhs_state.shape[axis] end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (#batch_shape - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local batches = batches_of(batch_shape)
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local rank = #batch_shape
    local shape, width = {}, 1
    for index = 1, rank do shape[index] = batch_shape[index] end
    shape[#shape + 1] = n
    if not vector then
        width = rhs_state.shape[#rhs_state.shape]
        shape[#shape + 1] = width
    end
    local result = tensor.empty(shape, "cpu", p_state.buffer.dtype)
    if cpu_solve.lu_solve(p_state, l_state, u_state, rhs_state, tensor.state(result),
        batches, n, width, transpose, batch_map) then
        return result
    end
end

function direct.cholesky_solve(matrix, right_hand_side, state, rhs_state, n, batch_shape, vector, width,
    expanded, upper, refine)
    local right_state = tensor.state(right_hand_side)
    if state.buffer.device ~= "cpu" or not right_state or right_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(state) or not layout.is_contiguous(right_state)
        or state.buffer.dtype ~= right_state.buffer.dtype
        or capture.current() or replay.current()
        or registry.tracked(matrix) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = right_state.shape
    local core = vector and 1 or 2
    if #shape < core then return nil end
    local rhs_batch_rank = #shape - core
    if rhs_batch_rank > #batch_shape then return nil end
    if vector then
        if shape[#shape] ~= n then return nil end
    elseif shape[#shape - 1] ~= n or shape[#shape] ~= width then return nil end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = shape[axis] end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (#batch_shape - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local batches = batches_of(batch_shape)
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local shape_out, width_out = {}, 1
    for index = 1, #batch_shape do shape_out[index] = batch_shape[index] end
    shape_out[#shape_out + 1] = n
    if not vector then
        width_out = width
        shape_out[#shape_out + 1] = width_out
    end
    local result = tensor.empty(shape_out, "cpu", state.buffer.dtype)
    if cpu_cholesky.solve(state, right_state, tensor.state(result), batches, n, width_out,
        refine, batch_map) then
        return result
    end
end

function direct.solve_triangular_right(matrix, right_hand_side, state, rhs_state, n, batch_shape, upper, unit)
    if state.buffer.device ~= "cpu" or rhs_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(state) or not layout.is_contiguous(rhs_state)
        or capture.current() or replay.current()
        or registry.tracked(matrix) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local batch_rank = #batch_shape
    local rhs_rank = #rhs_state.shape
    if rhs_rank < 2 then return nil end
    local rhs_batch_rank = rhs_rank - 2
    if rhs_batch_rank > batch_rank then return nil end
    local rhs_batch_shape = {}
    for axis = 1, rhs_batch_rank do rhs_batch_shape[axis] = rhs_state.shape[axis] end
    for axis = 1, batch_rank do
        local rhs_dimension = axis <= batch_rank - rhs_batch_rank and 1
            or rhs_batch_shape[axis - (batch_rank - rhs_batch_rank)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return nil end
    end
    local rows = rhs_state.shape[rhs_rank - 1]
    local batches = 1
    for axis = 1, batch_rank do batches = batches * batch_shape[axis] end
    local shape = {}
    for axis = 1, batch_rank do shape[axis] = batch_shape[axis] end
    shape[batch_rank + 1], shape[batch_rank + 2] = rows, n
    local batch_map = broadcast_batch_map(batch_shape, rhs_batch_shape, batches)
    local solution = tensor.empty(shape, "cpu", state.buffer.dtype)
    if cpu_solve.triangular_right(state, rhs_state, tensor.state(solution), batches, n, rows,
        "linalg.solve_triangular", upper, unit, batch_map) then
        return solution
    end
end

return direct
