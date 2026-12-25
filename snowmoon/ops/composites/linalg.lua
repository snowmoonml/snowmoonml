-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu_cholesky = require("snowmoon.backend.cpu.cholesky")
local cpu_eigh = require("snowmoon.backend.cpu.eigh")
local cpu_qr = require("snowmoon.backend.cpu.qr")
local cpu_solve = require("snowmoon.backend.cpu.solve")
local cpu_svd = require("snowmoon.backend.cpu.svd")
local device_module = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local einsum = require("snowmoon.ops.composites.einsum")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local pad = require("snowmoon.ops.primitives.pad")
local registry = require("snowmoon.ops.registry")
local op = registry.call
local order = require("snowmoon.ops.primitives.order")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local linalg_vectors = require("snowmoon.ops.composites.linalg_vectors")

local linalg = {}
linalg.diag_embed = linalg_vectors.diag_embed
linalg.cross = linalg_vectors.cross
linalg.diagonal = linalg_vectors.diagonal
linalg.vector_norm = linalg_vectors.vector_norm
linalg.cg = linalg_vectors.cg
linalg.matrix_norm = linalg_vectors.matrix_norm
linalg.polar = linalg_vectors.polar
linalg.vander = linalg_vectors.vander
linalg.matrix_exp = linalg_vectors.matrix_exp
linalg.tensorinv = linalg_vectors.tensorinv
linalg.multi_dot = linalg_vectors.multi_dot

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        label .. " must be an integer >= " .. minimum)
    return value
end

local function scalar_entry(row, column)
    return row:slice(1, column, column):squeeze(1)
end

function linalg.eye(rows, columns, options)
    if type(columns) == "table" and options == nil then
        options, columns = columns, rows
    end
    if columns == nil then columns = rows end
    integer(rows, "eye rows", 0)
    integer(columns, "eye columns", 0)
    if options == nil then options = {} end
    assert(type(options) == "table", "eye options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device", "unknown eye option: " .. tostring(key))
    end
    local format = dtype.resolve(options.dtype or "float32")
    assert(format.name == "float32" or format.name == "float64", "eye supports float32 and float64")
    local target = device_module.normalize(options.device)
    assert(rows * columns < 2^51, "eye matrix exceeds the tensor allocation range")
    capture.require_eager("linalg.eye")
    local values = {}
    for row = 1, rows do
        for column = 1, columns do
            values[#values + 1] = row == column and 1 or 0
        end
    end
    return tensor.new(values, { rows, columns }, { device = target, dtype = format.name })
end

function linalg.trace(input)
    local state = require_float_tensor(input, "trace")
    local shape = state.shape
    assert(#shape >= 2, "trace expects a tensor with at least two dimensions")
    assert(shape[#shape - 1] == shape[#shape], "trace requires equal trailing matrix dimensions")
    return einsum("...ii->...", input)
end

local function empty_vector(input)
    local shape = input:shape()
    if shape[2] > 0 then return input:slice(1, 1, 0):select(2, 1) end
    return input:slice(1, 1, 0):slice(2, 1, 0):reshape({ 0 })
end

local function diagonal_extract(input, offset)
    local shape = input:shape()
    local rows, columns = shape[1], shape[2]
    local first = math.max(1, 1 - offset)
    local last = math.min(rows, columns - offset)
    if last < first then return empty_vector(input) end
    local entries = {}
    for row = first, last do
        local column = row + offset
        entries[#entries + 1] = input:select(1, row):select(1, column)
    end
    return joining.stack(entries, 1)
end

local function diagonal_embed(input, offset)
    capture.require_eager("linalg.diag of a vector")
    local state = require_float_tensor(input, "diag")
    local length = state.shape[1]
    local size = length + math.abs(offset)
    assert(size * size < 2^51, "diag matrix exceeds the tensor allocation range")
    local start_row = math.max(1, 1 - offset)
    local before = start_row - 1
    local after = size - before - length

    local values = {}
    for _ = 1, size * size do values[#values + 1] = 0 end
    for index = 1, length do
        local row = before + index
        local column = row + offset
        values[(row - 1) * size + column] = 1
    end
    local selector = tensor.new(values, { size, size },
        { device = state.buffer.device, dtype = state.buffer.dtype })
    local padded = pad(input, { { before, after } })
    return selector * padded:reshape({ size, 1 })
end

function linalg.diag(input, offset)
    if offset == nil then offset = 0 end
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "diag offset must be an exact integer")
    local state = require_float_tensor(input, "diag")
    local rank = #state.shape
    if rank == 1 then return diagonal_embed(input, offset) end
    if rank == 2 then return diagonal_extract(input, offset) end
    error("diag expects a 1D or 2D tensor")
end

function linalg.outer(left, right)
    local left_state = require_float_tensor(left, "outer")
    local right_state = require_float_tensor(right, "outer")
    assert(#left_state.shape == 1 and #right_state.shape == 1, "outer expects two 1D tensors")
    return einsum("i,j->ij", left, right)
end

function linalg.dot(left, right)
    local left_state = require_float_tensor(left, "dot")
    local right_state = require_float_tensor(right, "dot")
    assert(#left_state.shape == 1 and #right_state.shape == 1, "dot expects two 1D tensors")
    assert(left_state.shape[1] == right_state.shape[1], "dot tensors must have matching lengths")
    return einsum("i,i->", left, right)
end

function linalg.cholesky(input)
    local state = require_float_tensor(input, "cholesky")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank],
        "cholesky expects a square matrix on the trailing two dimensions")
    local n = shape[rank]
    assert(n > 0, "cholesky expects a non-empty matrix")
    local format = state.buffer.dtype
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, rank - 2 do batches = batches * shape[index] end
        local result = tensor.empty(shape, "cpu", format)
        if cpu_cholesky.run(state, tensor.state(result), batches, n, "linalg.cholesky") then return result end
    end
    local column_rank = rank - 1
    local columns = {}
    for column_index = 1, n do
        local current = input:select(rank, column_index)
        for previous = 1, column_index - 1 do
            local earlier = columns[previous]
            local coefficient = earlier:select(column_rank, column_index):unsqueeze(column_rank)
            current = current - earlier * coefficient
        end
        local diagonal = current:select(column_rank, column_index)
        if not capture.current() and not replay.current() then
            assert(diagonal:detach():min():get() > 0,
                "linalg.cholesky requires a positive-definite matrix")
        end
        local root = diagonal:sqrt()
        local entries = {}
        for row_index = 1, n do
            local value = current:select(column_rank, row_index)
            if row_index < column_index then
                entries[row_index] = value * 0
            elseif row_index == column_index then
                entries[row_index] = root
            else
                entries[row_index] = value / root
            end
        end
        columns[column_index] = joining.stack(entries, column_rank)
    end
    return joining.stack(columns, rank)
end

local function validate_matrix(value, name)
    local state = require_float_tensor(value, name)
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank],
        name .. " expects a square matrix on the trailing two dimensions")
    local n = shape[rank]
    assert(n > 0, name .. " expects a non-empty matrix")
    local batch_shape = {}
    for index = 1, rank - 2 do
        assert(shape[index] > 0, name .. " batch dimensions must be positive")
        batch_shape[index] = shape[index]
    end
    return state, n, batch_shape
end

local function same_batch(left, right)
    if #left ~= #right then return false end
    for index = 1, #left do
        if left[index] ~= right[index] then return false end
    end
    return true
end

local function axis_iota(matrix, axis, format)
    local probe = matrix:select(axis, 1)
    local zeros = probe:eq(0) * 0
    local zero_rank = #tensor.state(zeros).shape
    return order.argsort(zeros, zero_rank):cast(format)
end

local function identity_from_iota(iota, batch_rank)
    return iota:unsqueeze(batch_rank + 2):eq(iota:unsqueeze(batch_rank + 1))
end

local function tensor_eliminate(matrix, rhs, name, determinant_only)
    local state, n, batch_shape = validate_matrix(matrix, name)
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    local rank = batch_rank + 2
    local row_axis, column_axis = rank - 1, rank
    local work = determinant_only and matrix or joining.concat({ matrix, rhs }, column_axis)
    local width = tensor.state(work).shape[column_axis]
    local rhs_width = width - n
    local iota_rows = axis_iota(matrix, column_axis, format)
    local determinant, sign
    local function row_cast(vector) return vector:unsqueeze(batch_rank + 1) end
    local function row_mask(vector) return vector:unsqueeze(batch_rank + 2) end
    for column = 1, n do
        local column_values = work:select(column_axis, column)
        local active = iota_rows:ge(column)
        local masked = op("where", active, column_values:abs(), -math.huge)
        local pivot_integer = op("argmax", masked, batch_rank + 1, true)
        local pivot_float = pivot_integer:cast(format)
        local pivot_batch = pivot_float:squeeze(batch_rank + 1)
        local mask_i = iota_rows:eq(column)
        local mask_p = iota_rows:eq(pivot_float)
        local pivot_row = (work * row_mask(mask_p)):sum(row_axis, false)
        local current_row = work:select(row_axis, column)
        work = work
            + (row_cast(pivot_row) - row_cast(current_row)) * row_mask(mask_i)
            + (row_cast(current_row) - row_cast(pivot_row)) * row_mask(mask_p)
        local row_after = work:select(row_axis, column)
        local pivot_value = row_after:select(batch_rank + 1, column)
        if determinant_only then
            local swap_sign = 1 - 2 * pivot_batch:ne(column)
            if determinant == nil then
                determinant = pivot_value
                sign = pivot_batch:eq(pivot_batch) * swap_sign
            else
                determinant = determinant * pivot_value
                sign = sign * swap_sign
            end
        elseif not capture.current() and not replay.current() then
            assert(pivot_value:abs():min():get() ~= 0, name .. " matrix is singular")
        end
        local safe_pivot = determinant_only and (pivot_value + pivot_value:eq(0)) or pivot_value
        local normalized_row = row_after / safe_pivot:unsqueeze(batch_rank + 1)
        local normalized_matrix = row_cast(normalized_row)
        local factors = work:select(column_axis, column):unsqueeze(batch_rank + 2)
        local updated = work - factors * normalized_matrix
        local target_mask = row_mask(mask_i)
        work = updated * (1 - target_mask) + normalized_matrix * target_mask
    end
    if determinant_only then return determinant * sign end
    return work:slice(column_axis, n + 1, n + rhs_width)
end

local function gaussian_solve(matrix, rhs, name)
    local matrix_state, n, batch_shape = validate_matrix(matrix, name)
    local rhs_state = assert(tensor.state(rhs), name .. " expects a tensor right-hand side")
    assert(rhs_state.buffer.device == matrix_state.buffer.device and rhs_state.buffer.dtype == matrix_state.buffer.dtype,
        name .. " matrix and right-hand side must share a device and dtype")
    local rhs_shape = rhs_state.shape
    local vector = #rhs_shape == #batch_shape + 1
    assert(vector or (#rhs_shape == #batch_shape + 2),
        name .. " right-hand side must be a vector or matrix matching the matrix batch dimensions")
    local rhs_batch = {}
    for index = 1, #batch_shape do rhs_batch[index] = rhs_shape[index] end
    assert(same_batch(batch_shape, rhs_batch),
        name .. " right-hand side batch dimensions must match the matrix")
    assert(rhs_shape[#rhs_shape - (vector and 0 or 1)] == n,
        name .. " right-hand side matrix dimension must match the matrix")
    local width = vector and 1 or rhs_shape[#rhs_shape]
    if matrix_state.buffer.device == "cpu" and layout.is_contiguous(matrix_state)
        and layout.is_contiguous(rhs_state)
        and not capture.current() and not replay.current()
        and not registry.tracked(matrix) and not registry.tracked(rhs)
        and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local shape = {}
        for index = 1, #batch_shape do shape[index] = batch_shape[index] end
        if vector then
            shape[#shape + 1] = n
        else
            shape[#shape + 1], shape[#shape + 2] = n, width
        end
        local solution = tensor.empty(shape, "cpu", matrix_state.buffer.dtype)
        if cpu_solve.solve(matrix_state, rhs_state, tensor.state(solution), batches, n, width, name) then
            return solution
        end
    end
    local right = vector and rhs:unsqueeze(#rhs_shape + 1) or rhs
    local solution = tensor_eliminate(matrix, right, name, false)
    if vector then solution = solution:squeeze(#batch_shape + 2) end
    return solution
end

function linalg.solve(matrix, rhs)
    return gaussian_solve(matrix, rhs, "linalg.solve")
end

function linalg.inv(matrix)
    local state, n, batch_shape = validate_matrix(matrix, "linalg.inv")
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(matrix) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local shape = {}
        for index = 1, #batch_shape do shape[index] = batch_shape[index] end
        shape[#shape + 1], shape[#shape + 2] = n, n
        local result = tensor.empty(shape, "cpu", format)
        if cpu_solve.inverse(state, tensor.state(result), batches, n, "linalg.inv") then return result end
    end
    local iota_rows = axis_iota(matrix, batch_rank + 2, format)
    local identity = identity_from_iota(iota_rows, batch_rank)
    return tensor_eliminate(matrix, identity, "linalg.inv", false)
end

function linalg.det(matrix)
    local state, n, batch_shape = validate_matrix(matrix, "linalg.det")
    local format = state.buffer.dtype
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(matrix) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local shape = {}
        for index = 1, #batch_shape do shape[index] = batch_shape[index] end
        local result = tensor.empty(shape, "cpu", format)
        if cpu_solve.det(state, tensor.state(result), batches, n) then return result end
    end
    return tensor_eliminate(matrix, nil, "linalg.det", true)
end

local function matrix_entry(matrix, row, column, batch_rank)
    local rank = batch_rank + 2
    return matrix:select(rank - 1, row):select(rank - 1, column)
end

local function replace_columns(matrix, first, second, new_first, new_second, batch_rank)
    local column_axis = batch_rank + 2
    local columns = tensor.state(matrix).shape[column_axis]
    local parts = {}
    if first > 1 then parts[#parts + 1] = matrix:slice(column_axis, 1, first - 1) end
    parts[#parts + 1] = new_first:unsqueeze(column_axis)
    if first + 1 <= second - 1 then
        parts[#parts + 1] = matrix:slice(column_axis, first + 1, second - 1)
    end
    parts[#parts + 1] = new_second:unsqueeze(column_axis)
    if second < columns then parts[#parts + 1] = matrix:slice(column_axis, second + 1, columns) end
    return joining.concat(parts, column_axis)
end

local function replace_rows(matrix, first, second, new_first, new_second, batch_rank)
    local row_axis = batch_rank + 1
    local rows = tensor.state(matrix).shape[row_axis]
    local parts = {}
    if first > 1 then parts[#parts + 1] = matrix:slice(row_axis, 1, first - 1) end
    parts[#parts + 1] = new_first:unsqueeze(row_axis)
    if first + 1 <= second - 1 then
        parts[#parts + 1] = matrix:slice(row_axis, first + 1, second - 1)
    end
    parts[#parts + 1] = new_second:unsqueeze(row_axis)
    if second < rows then parts[#parts + 1] = matrix:slice(row_axis, second + 1, rows) end
    return joining.concat(parts, row_axis)
end

local function rotate_columns(matrix, first, second, c, s, batch_rank)
    local column_axis = batch_rank + 2
    local first_column = matrix:select(column_axis, first)
    local second_column = matrix:select(column_axis, second)
    local c_vector = c:unsqueeze(batch_rank + 1)
    local s_vector = s:unsqueeze(batch_rank + 1)
    local new_first = c_vector * first_column - s_vector * second_column
    local new_second = s_vector * first_column + c_vector * second_column
    return replace_columns(matrix, first, second, new_first, new_second, batch_rank)
end

local function rotate_rows(matrix, first, second, c, s, batch_rank)
    local row_axis = batch_rank + 1
    local first_row = matrix:select(row_axis, first)
    local second_row = matrix:select(row_axis, second)
    local c_vector = c:unsqueeze(batch_rank + 1)
    local s_vector = s:unsqueeze(batch_rank + 1)
    local new_first = c_vector * first_row - s_vector * second_row
    local new_second = s_vector * first_row + c_vector * second_row
    return replace_rows(matrix, first, second, new_first, new_second, batch_rank)
end

local function permutation_vector(ids, iota, batch_rank, format)
    local rows = ids:cast(format):unsqueeze(batch_rank + 2)
    local columns = iota:unsqueeze(batch_rank + 1)
    return rows:eq(columns)
end

local function permutation_matrix(ids, iota, batch_rank, format)
    local old_columns = iota:unsqueeze(batch_rank + 2)
    local new_columns = ids:cast(format):unsqueeze(batch_rank + 1)
    return old_columns:eq(new_columns)
end

local function reorder_values(values, ids, iota, batch_rank, format)
    local permutation = permutation_vector(ids, iota, batch_rank, format)
    return permutation:matmul(values:unsqueeze(batch_rank + 2)):squeeze(batch_rank + 2)
end

local function reorder_columns(matrix, ids, iota, batch_rank, format)
    local permutation = permutation_matrix(ids, iota, batch_rank, format)
    return matrix:matmul(permutation)
end

local function rotation_coefficients(app, aqq, apq)
    local zero = apq:eq(0)
    local safe = apq + zero
    local tau = (aqq - app) / (2 * safe)
    local magnitude = tau:abs()
    local sign = 2 * tau:ge(0) - 1
    local t = sign / (magnitude + (1 + tau * tau):sqrt())
    t = t * (1 - zero)
    local c = 1 / (1 + t * t):sqrt()
    return c, t * c
end

local function validate_decomposition_options(options, name)
    if options == nil then return {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "sweeps" or key == "tol", "unknown " .. name .. " option: " .. tostring(key))
    end
    if options.tol ~= nil then
        local tol = options.tol
        assert(type(tol) == "number" and tol > 0 and tol < math.huge,
            name .. " tol must be a positive finite number")
        assert(not capture.current() and not replay.current(),
            name .. " tol is unavailable during JIT capture or replay")
    end
    return options
end

function linalg.eigh(input, options)
    local state, n, batch_shape = validate_matrix(input, "linalg.eigh")
    options = validate_decomposition_options(options, "linalg.eigh")
    local sweeps = options.sweeps == nil and math.min(12, math.max(4, n)) or options.sweeps
    assert(type(sweeps) == "number" and sweeps >= 1 and sweeps < 2^53 and sweeps % 1 == 0,
        "linalg.eigh sweeps must be a positive exact integer")
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    local rank = batch_rank + 2
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local value_shape, vector_shape = {}, {}
        for index = 1, #batch_shape do
            value_shape[index], vector_shape[index] = batch_shape[index], batch_shape[index]
        end
        value_shape[#value_shape + 1] = n
        vector_shape[#vector_shape + 1] = n
        vector_shape[#vector_shape + 1] = n
        local values = tensor.empty(value_shape, "cpu", format)
        local vectors = tensor.empty(vector_shape, "cpu", format)
        if cpu_eigh.run(state, tensor.state(values), tensor.state(vectors), batches, n, sweeps, options.tol) then
            return values, vectors
        end
    end
    local matrix = input
    local row_iota = axis_iota(matrix, rank, format)
    local column_iota = axis_iota(matrix, rank - 1, format)
    local iota = row_iota
    local identity = identity_from_iota(iota, batch_rank)
    local vectors = identity
    for _ = 1, sweeps do
        for first = 1, n - 1 do
            for second = first + 1, n do
                local app = matrix_entry(matrix, first, first, batch_rank)
                local aqq = matrix_entry(matrix, second, second, batch_rank)
                local apq = matrix_entry(matrix, first, second, batch_rank)
                local c, s = rotation_coefficients(app, aqq, apq)
                matrix = rotate_columns(matrix, first, second, c, s, batch_rank)
                matrix = rotate_rows(matrix, first, second, c, s, batch_rank)
                vectors = rotate_columns(vectors, first, second, c, s, batch_rank)
            end
        end
        if options.tol ~= nil then
            local diagonal = matrix * identity
            local off_diagonal = matrix - diagonal
            local off_max = off_diagonal:abs():max():get()
            local diagonal_max = diagonal:abs():max():get()
            if off_max <= options.tol * math.max(1, diagonal_max) then break end
        end
    end
    local diagonal = (matrix * identity):sum(rank, false)
    local ids = order.argsort(diagonal, batch_rank + 1)
    local values = reorder_values(diagonal, ids, iota, batch_rank, format)
    vectors = reorder_columns(vectors, ids, iota, batch_rank, format)
    local row_weights = row_iota:unsqueeze(rank)
    local orientation = (vectors * row_weights):sum(rank - 1, true):ge(0)
    vectors = vectors * (orientation:cast(format) * 2 - 1)
    return values, vectors
end

local function validate_rectangular(value, name)
    local state = require_float_tensor(value, name)
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, name .. " expects a matrix with at least two dimensions")
    local rows, columns = shape[rank - 1], shape[rank]
    assert(rows > 0 and columns > 0, name .. " expects a non-empty matrix")
    local batch_shape = {}
    for index = 1, rank - 2 do
        assert(shape[index] > 0, name .. " batch dimensions must be positive")
        batch_shape[index] = shape[index]
    end
    return state, rows, columns, batch_shape
end

function linalg.svd(input, options)
    local state, input_rows, input_columns, batch_shape = validate_rectangular(input, "linalg.svd")
    options = validate_decomposition_options(options, "linalg.svd")
    local transposed = input_rows < input_columns
    local rank = #state.shape
    local matrix = transposed and input:transpose(rank - 1, rank) or input
    local rows, columns = transposed and input_columns or input_rows, transposed and input_rows or input_columns
    local k = columns
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    local row_axis, column_axis = batch_rank + 1, batch_rank + 2
    local sweeps = options.sweeps == nil and math.min(12, math.max(4, k)) or options.sweeps
    assert(type(sweeps) == "number" and sweeps >= 1 and sweeps < 2^53 and sweeps % 1 == 0,
        "linalg.svd sweeps must be a positive exact integer")
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local left_shape, value_shape, right_shape = {}, {}, {}
        for index = 1, #batch_shape do
            left_shape[index], value_shape[index], right_shape[index] =
                batch_shape[index], batch_shape[index], batch_shape[index]
        end
        left_shape[#left_shape + 1], left_shape[#left_shape + 2] = input_rows, k
        value_shape[#value_shape + 1] = k
        right_shape[#right_shape + 1], right_shape[#right_shape + 2] = k, input_columns
        local left = tensor.empty(left_shape, "cpu", format)
        local values = tensor.empty(value_shape, "cpu", format)
        local right = tensor.empty(right_shape, "cpu", format)
        if cpu_svd.run(state, tensor.state(left), tensor.state(values), tensor.state(right),
            batches, input_rows, input_columns, sweeps, options.tol) then
            return left, values, right
        end
    end
    local iota_columns = axis_iota(matrix, row_axis, format)
    local identity = identity_from_iota(iota_columns, batch_rank)
    local vectors = identity
    for _ = 1, sweeps do
        for first = 1, k - 1 do
            for second = first + 1, k do
                local first_column = matrix:select(column_axis, first)
                local second_column = matrix:select(column_axis, second)
                local alpha = (first_column * first_column):sum(batch_rank + 1, false)
                local beta = (second_column * second_column):sum(batch_rank + 1, false)
                local gamma = (first_column * second_column):sum(batch_rank + 1, false)
                local c, s = rotation_coefficients(alpha, beta, gamma)
                matrix = rotate_columns(matrix, first, second, c, s, batch_rank)
                vectors = rotate_columns(vectors, first, second, c, s, batch_rank)
            end
        end
        if options.tol ~= nil then
            local gram = matrix:transpose(row_axis, column_axis):matmul(matrix)
            local diagonal = gram * identity
            local off_diagonal = gram - diagonal
            local off_max = off_diagonal:abs():max():get()
            local diagonal_max = diagonal:abs():max():get()
            if off_max <= options.tol * math.max(1, diagonal_max) then break end
        end
    end
    local singular = ((matrix * matrix):sum(row_axis, false)):sqrt()
    local ids = order.argsort(singular, batch_rank + 1, { descending = true })
    local values = reorder_values(singular, ids, iota_columns, batch_rank, format)
    matrix = reorder_columns(matrix, ids, iota_columns, batch_rank, format)
    vectors = reorder_columns(vectors, ids, iota_columns, batch_rank, format)
    local zero_values = values:eq(0)
    local safe = values + zero_values
    local left = matrix / safe:unsqueeze(row_axis)
    local iota_rows = axis_iota(matrix, column_axis, format)
    local identity_rows = identity_from_iota(iota_rows, batch_rank)
    for column = 1, k do
        local zero_mask = values:select(batch_rank + 1, column):eq(0)
        local residual = identity_rows
        if column > 1 then
            local existing = left:slice(column_axis, 1, column - 1)
            residual = identity_rows - existing:matmul(existing:transpose(row_axis, column_axis))
        end
        local norms = (residual * residual):sum(row_axis, true)
        local pick = norms:argmax(column_axis, true):cast(format)
        local column_positions = iota_rows:unsqueeze(batch_rank + 1):eq(pick)
        local chosen = (residual * column_positions):sum(column_axis, false)
        local norm_squared = (chosen * chosen):sum(batch_rank + 1, false)
        local chosen_norm = (norm_squared + norm_squared:eq(0)):sqrt()
        local chosen_unit = chosen / chosen_norm:unsqueeze(batch_rank + 1)
        local old_column = left:select(column_axis, column)
        local zero_vector = zero_mask:unsqueeze(batch_rank + 1)
        local replacement = zero_vector * chosen_unit + (1 - zero_vector) * old_column
        local column_mask = iota_columns:unsqueeze(batch_rank + 1):eq(column)
        left = left + (replacement:unsqueeze(batch_rank + 2) - old_column:unsqueeze(batch_rank + 2))
            * column_mask
    end
    local right_transposed = vectors:transpose(row_axis, column_axis)
    if transposed then
        return vectors, values, left:transpose(row_axis, column_axis)
    end
    return left, values, right_transposed
end

local function svd_threshold_options(input, state, options, name)
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg." .. name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "rcond" or key == "sweeps" or key == "tol",
            "unknown linalg." .. name .. " option: " .. tostring(key))
    end
    local rcond = options.rcond
    if rcond == nil then rcond = state.buffer.dtype == "float32" and 1e-6 or 1e-12 end
    assert(type(rcond) == "number" and rcond > 0 and rcond < math.huge,
        "linalg." .. name .. " rcond must be positive and finite")
    local svd_options = {}
    if options.sweeps ~= nil then svd_options.sweeps = options.sweeps end
    if options.tol ~= nil then svd_options.tol = options.tol end
    return rcond, svd_options
end

local function triangular_arguments(matrix, right_hand_side, name)
    local matrix_state, n, batch_shape = validate_matrix(matrix, name)
    local rhs_state = assert(tensor.state(right_hand_side), name .. " expects a tensor right-hand side")
    assert(rhs_state.buffer.dtype == "float32" or rhs_state.buffer.dtype == "float64",
        name .. " supports float32 and float64 tensors")
    assert(rhs_state.buffer.device == matrix_state.buffer.device
        and rhs_state.buffer.dtype == matrix_state.buffer.dtype,
        name .. " matrix and right-hand side must share a device and dtype")
    local rhs_shape = rhs_state.shape
    local vector = #rhs_shape == #batch_shape + 1
    assert(vector or #rhs_shape == #batch_shape + 2,
        name .. " right-hand side must be a vector or matrix matching the matrix batch dimensions")
    for axis = 1, #batch_shape do
        assert(rhs_shape[axis] == batch_shape[axis],
            name .. " right-hand side batch dimensions must match the matrix")
    end
    assert(rhs_shape[#rhs_shape - (vector and 0 or 1)] == n,
        name .. " right-hand side matrix dimension must match the matrix")
    return matrix_state, rhs_state, n, batch_shape, vector, vector and 1 or rhs_shape[#rhs_shape]
end

function linalg.cholesky_inverse(factor)
    local state, _, batch_shape = validate_matrix(factor, "linalg.cholesky_inverse")
    local format = state.buffer.dtype
    local rank = #state.shape
    local batch_rank = #batch_shape
    local iota = axis_iota(factor, rank, format)
    local identity = identity_from_iota(iota, batch_rank):cast(format)
    local inverse_factor = linalg.solve_triangular(factor, identity, { upper = false })
    return inverse_factor:transpose(rank - 1, rank):matmul(inverse_factor)
end

function linalg.svdvals(input, options)
    local _, values = linalg.svd(input, options)
    return values
end

function linalg.eigvalsh(input, options)
    return linalg.eigh(input, options)
end

function linalg.orth(input)
    local orthogonal = linalg.qr(input, { mode = "reduced" })
    return orthogonal
end

function linalg.diagflat(input, options)
    local state = require_float_tensor(input, "diagflat")
    local flat = input:reshape({ state.count })
    return linalg.diag_embed(flat, options)
end

function linalg.solve_triangular(matrix, right_hand_side, options)
    local matrix_state, rhs_state, n, batch_shape, vector, width = triangular_arguments(
        matrix, right_hand_side, "linalg.solve_triangular")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.solve_triangular options must be a table")
    for key in pairs(options) do
        assert(key == "upper" or key == "unitriangular", "unknown linalg.solve_triangular option: " .. tostring(key))
    end
    local upper = options.upper
    if upper == nil then upper = true end
    local unit = options.unitriangular
    if unit == nil then unit = false end
    assert(type(upper) == "boolean", "linalg.solve_triangular upper must be a boolean")
    assert(type(unit) == "boolean", "linalg.solve_triangular unitriangular must be a boolean")
    local format = matrix_state.buffer.dtype
    if matrix_state.buffer.device == "cpu" and layout.is_contiguous(matrix_state)
        and layout.is_contiguous(rhs_state)
        and not capture.current() and not replay.current()
        and not registry.tracked(matrix) and not registry.tracked(right_hand_side)
        and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local shape = {}
        for index = 1, #batch_shape do shape[index] = batch_shape[index] end
        if vector then
            shape[#shape + 1] = n
        else
            shape[#shape + 1], shape[#shape + 2] = n, width
        end
        local solution = tensor.empty(shape, "cpu", format)
        if cpu_solve.triangular(matrix_state, rhs_state, tensor.state(solution), batches, n, width,
            "linalg.solve_triangular", upper, unit) then
            return solution
        end
    end
    local adjusted = matrix
    if unit then
        local batch_rank = #batch_shape
        local iota = axis_iota(matrix, #matrix_state.shape, format)
        local identity = identity_from_iota(iota, batch_rank)
        adjusted = op("where", identity, 1, matrix)
    end
    local rank = #matrix_state.shape
    local inverse = linalg.inv(adjusted)
    local right = vector and right_hand_side:unsqueeze(#rhs_state.shape + 1) or right_hand_side
    local solution = inverse:matmul(right)
    if vector then solution = solution:squeeze(#batch_shape + 2) end
    return solution
end

function linalg.cholesky_solve(matrix, right_hand_side)
    local matrix_state, _, _, _, _, _ = triangular_arguments(matrix, right_hand_side, "linalg.cholesky_solve")
    local factor = linalg.cholesky(matrix)
    local intermediate = linalg.solve_triangular(factor, right_hand_side, { upper = false })
    local rank = #matrix_state.shape
    return linalg.solve_triangular(factor:transpose(rank - 1, rank), intermediate, { upper = true })
end

function linalg.matrix_rank(input, options)
    local state, _, _, batch_shape = validate_rectangular(input, "linalg.matrix_rank")
    local rcond, svd_options = svd_threshold_options(input, state, options, "matrix_rank")
    local _, values = linalg.svd(input, svd_options)
    local singular_axis = #batch_shape + 1
    local largest = values:max(singular_axis, true)
    local keep = values:gt(largest * rcond)
    local flags = op("where", keep, 1, 0)
    return flags:sum(singular_axis, false):cast("int64")
end

function linalg.cond(input, options)
    local state, _, _, batch_shape = validate_rectangular(input, "linalg.cond")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.cond options must be a table")
    for key in pairs(options) do
        assert(key == "sweeps" or key == "tol", "unknown linalg.cond option: " .. tostring(key))
    end
    local svd_options = {}
    if options.sweeps ~= nil then svd_options.sweeps = options.sweeps end
    if options.tol ~= nil then svd_options.tol = options.tol end
    local _, values = linalg.svd(input, svd_options)
    local singular_axis = #batch_shape + 1
    local score = values:max(singular_axis, false)
    local positive = values:gt(0)
    local flags = op("where", positive, 0, 1)
    local has_zero = flags:sum(singular_axis, false):gt(0)
    local safe = op("where", positive, values, 1)
    local smallest = op("min", safe, singular_axis, false)
    return op("where", has_zero, math.huge, score / smallest)
end

function linalg.lstsq(input, right_hand_side, options)
    local state, rows, columns, batch_shape = validate_rectangular(input, "linalg.lstsq")
    local rhs_state = require_float_tensor(right_hand_side, "linalg.lstsq right_hand_side")
    assert(rhs_state.buffer.device == state.buffer.device and rhs_state.buffer.dtype == state.buffer.dtype,
        "linalg.lstsq matrix and right-hand side must share device and dtype")
    local batch_rank = #batch_shape
    for axis = 1, batch_rank do
        assert(rhs_state.shape[axis] == batch_shape[axis],
            "linalg.lstsq right-hand side batch dimensions must match the matrix")
    end
    local vector = #rhs_state.shape == batch_rank + 1
    local matrix_rhs = #rhs_state.shape == batch_rank + 2
    assert(vector or matrix_rhs, "linalg.lstsq right_hand_side must have shape {..., m} or {..., m, k}")
    assert(rhs_state.shape[batch_rank + 1] == rows,
        "linalg.lstsq right-hand side leading matrix dimension must match matrix rows")
    local inverse = linalg.pinv(input, options)
    local rhs = right_hand_side
    if vector then
        local shape = {}
        for axis = 1, batch_rank do shape[#shape + 1] = batch_shape[axis] end
        shape[#shape + 1], shape[#shape + 2] = rows, 1
        rhs = right_hand_side:reshape(shape)
    end
    local solution = inverse:matmul(rhs)
    if vector then
        local shape = {}
        for axis = 1, batch_rank do shape[axis] = batch_shape[axis] end
        shape[batch_rank + 1] = columns
        return solution:reshape(shape)
    end
    return solution
end

function linalg.matrix_power(input, exponent)
    local state, n, batch_shape = validate_matrix(input, "linalg.matrix_power")
    assert(type(exponent) == "number" and exponent == exponent and math.abs(exponent) < 2^53
        and exponent % 1 == 0, "linalg.matrix_power exponent must be an exact integer")
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    if exponent == 0 then
        local iota = axis_iota(input, #state.shape, format)
        return identity_from_iota(iota, batch_rank):cast(format)
    end
    local base = input
    if exponent < 0 then
        base = linalg.inv(input)
        exponent = -exponent
    end
    local iota = axis_iota(input, #state.shape, format)
    local result = identity_from_iota(iota, batch_rank):cast(format)
    local power = exponent
    while power > 0 do
        if power % 2 == 1 then result = result:matmul(base) end
        power = math.floor(power / 2)
        if power > 0 then base = base:matmul(base) end
    end
    return result
end

function linalg.slogdet(matrix)
    local state, n, batch_shape = validate_matrix(matrix, "linalg.slogdet")
    local format = state.buffer.dtype
    local shape = {}
    for index = 1, #batch_shape do shape[index] = batch_shape[index] end
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(matrix) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local sign = tensor.empty(shape, "cpu", format)
        local logabs = tensor.empty(shape, "cpu", format)
        if cpu_solve.slogdet(state, tensor.state(sign), tensor.state(logabs), batches, n) then
            return sign, logabs
        end
    end
    local determinant = tensor_eliminate(matrix, nil, "linalg.slogdet", true)
    local sign = op("where", determinant:gt(0), 1,
        op("where", determinant:lt(0), -1, op("where", determinant:eq(0), 0, determinant)))
    local logabs = determinant:abs():log()
    return sign, logabs
end

function linalg.pinv(input, options)
    local state, input_rows, input_columns, batch_shape = validate_rectangular(input, "linalg.pinv")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.pinv options must be a table")
    for key in pairs(options) do
        assert(key == "rcond" or key == "sweeps" or key == "tol",
            "unknown linalg.pinv option: " .. tostring(key))
    end
    local rcond = options.rcond
    if rcond == nil then rcond = state.buffer.dtype == "float32" and 1e-6 or 1e-12 end
    assert(type(rcond) == "number" and rcond > 0 and rcond < math.huge,
        "linalg.pinv rcond must be positive and finite")
    local svd_options = {}
    if options.sweeps ~= nil then svd_options.sweeps = options.sweeps end
    if options.tol ~= nil then svd_options.tol = options.tol end
    local left, values, right_transposed = linalg.svd(input, svd_options)
    local rank = #state.shape
    local batch_rank = #batch_shape
    local singular_axis = batch_rank + 1
    local row_axis, column_axis = rank - 1, rank
    local largest = values:max(singular_axis, true)
    local keep = values:gt(largest * rcond)
    local safe = op("where", keep, values, 1)
    local inverse = op("where", keep, 1 / safe, 0)
    local scaled_left = left * inverse:unsqueeze(row_axis)
    local transpose = right_transposed:transpose(row_axis, column_axis)
    return transpose:matmul(scaled_left:transpose(row_axis, column_axis))
end

function linalg.qr(input, options)
    local state, rows, columns, batch_shape = validate_rectangular(input, "linalg.qr")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.qr options must be a table")
    for key in pairs(options) do
        assert(key == "mode", "unknown linalg.qr option: " .. tostring(key))
    end
    local mode = options.mode == nil and "reduced" or options.mode
    assert(mode == "reduced" or mode == "complete", "linalg.qr mode must be 'reduced' or 'complete'")
    local format = state.buffer.dtype
    local batch_rank = #batch_shape
    local rank = batch_rank + 2
    local row_axis, column_axis = rank - 1, rank
    if state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order() then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local complete = mode == "complete"
        local q_columns = complete and rows or math.min(rows, columns)
        local r_rows = complete and rows or math.min(rows, columns)
        local q_shape, r_shape = {}, {}
        for index = 1, #batch_shape do
            q_shape[index], r_shape[index] = batch_shape[index], batch_shape[index]
        end
        q_shape[#q_shape + 1], q_shape[#q_shape + 2] = rows, q_columns
        r_shape[#r_shape + 1], r_shape[#r_shape + 2] = r_rows, columns
        local orthogonal = tensor.empty(q_shape, "cpu", format)
        local upper = tensor.empty(r_shape, "cpu", format)
        if cpu_qr.run(state, tensor.state(orthogonal), tensor.state(upper), batches, rows, columns, complete) then
            return orthogonal, upper
        end
    end
    local iota_rows = axis_iota(input, column_axis, format)
    local iota_columns = axis_iota(input, row_axis, format)
    local matrix = input
    local orthogonal = identity_from_iota(iota_rows, batch_rank)
    local steps = math.min(rows, columns)
    for step = 1, steps do
        local column = matrix:select(column_axis, step)
        local active = iota_rows:ge(step)
        local x = column * active
        local norm_squared = (x * x):sum(batch_rank + 1, false)
        local norm = norm_squared:sqrt()
        local diagonal = x:select(batch_rank + 1, step)
        local sign = 2 * diagonal:ge(0) - 1
        local alpha = -(sign * norm)
        local alpha_column = alpha:unsqueeze(batch_rank + 1)
        local row_mask = iota_rows:eq(step)
        local vector = x - alpha_column * row_mask
        local vector_norm_squared = (vector * vector):sum(batch_rank + 1, false)
        local nonzero = norm_squared:ne(0)
        local safe = vector_norm_squared + (1 - nonzero)
        local unit = vector / safe:sqrt():unsqueeze(batch_rank + 1)
        unit = unit * nonzero:unsqueeze(batch_rank + 1)
        local unit_row = unit:unsqueeze(batch_rank + 2)
        local projected = (unit_row * matrix):sum(batch_rank + 1, false)
        matrix = matrix - 2 * unit_row * projected:unsqueeze(batch_rank + 1)
        local unit_column = unit:unsqueeze(batch_rank + 1)
        local projection = (orthogonal * unit_column):sum(column_axis, true)
        orthogonal = orthogonal - 2 * projection * unit_column
    end
    local row_grid = iota_rows:unsqueeze(batch_rank + 2)
    local column_grid = iota_columns:unsqueeze(batch_rank + 1)
    matrix = matrix * (1 - row_grid:gt(column_grid))
    if mode == "complete" then return orthogonal, matrix end
    local k = steps
    local reduced_orthogonal = orthogonal:slice(column_axis, 1, k)
    local reduced_matrix = matrix:slice(row_axis, 1, k)
    return reduced_orthogonal, reduced_matrix
end

return linalg
