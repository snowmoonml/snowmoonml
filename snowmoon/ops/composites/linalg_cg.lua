-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local joining = require("snowmoon.ops.primitives.concat")
local linalg_vectors = require("snowmoon.ops.composites.linalg_vectors")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

local function normalize_rhs(value, matrix_state, batch_shape, n, label, what)
    local state = assert(tensor.state(value), label .. " " .. what .. " must be a tensor")
    assert(state.buffer.device == matrix_state.buffer.device and state.buffer.dtype == matrix_state.buffer.dtype,
        label .. " " .. what .. " must share dtype and device with the matrix")
    local shape, rank = state.shape, #state.shape
    local b = #batch_shape
    local vector, width
    if rank == 1 then
        assert(shape[1] == n, label .. " " .. what .. " must be a vector matching the matrix")
        vector, width = true, 1
    elseif rank == b + 1 and shape[rank] == n then
        vector, width = true, 1
    elseif rank == 2 and b == 0 and shape[1] == n and shape[2] >= 0 then
        vector, width = false, shape[2]
    elseif rank == b + 2 and shape[rank - 1] == n then
        vector, width = false, shape[rank]
    elseif rank == b + 2 and shape[rank - 1] ~= n then
        error(label .. " " .. what .. " matrix dimension must match the matrix", 0)
    else
        error(label .. " " .. what .. " must be a vector or matrix matching the matrix batch dimensions", 0)
    end
    if not vector then assert(width >= 1, label .. " " .. what .. " matrix must have positive width") end
    local prefix = vector and (rank - 1) or (rank - 2)
    if prefix > b then error(label .. " " .. what .. " batch dimensions must match the matrix", 0) end
    for axis = 1, prefix do
        local dimension = shape[axis]
        local matrix_axis = b - prefix + axis
        assert(dimension == 1 or dimension == batch_shape[matrix_axis],
            label .. " " .. what .. " batch dimensions must match the matrix")
    end
    if rank == 2 and b > 0 and vector and shape[2] == n then
        -- Rank-2 vector RHS against a batched matrix can broadcast its batch axis.
        local leading = shape[1]
        assert(leading == 1 or leading == batch_shape[b],
            label .. " " .. what .. " batch dimensions must match the matrix")
    end
    local target = {}
    for axis = 1, b do target[axis] = batch_shape[axis] end
    target[b + 1] = n
    if not vector then target[b + 2] = width end
    local expanded = value
    local same = #shape == #target
    if same then
        for axis = 1, #shape do
            if shape[axis] ~= target[axis] then same = false break end
        end
    end
    if not same then expanded = expanded:expand(target) end
    return expanded, vector, width
end

local function flatten_batches(value, batched, batches, vector, n, width)
    if not batched then return value end
    local packed = value
    local state = tensor.state(packed)
    if not require("snowmoon.core.layout").is_contiguous(state) then packed = packed:contiguous() end
    if vector then return packed:reshape({ batches, n }) end
    return packed:reshape({ batches, n, width })
end

local function dot(left, right)
    return (left * right):sum():get()
end

local function solve_vector(apply_matrix, right_hand_side, x0, preconditioner, max_iterations, tolerance,
    device, format)
    local n = tensor.state(right_hand_side).shape[1]
    local function apply_preconditioner(residual)
        if preconditioner == nil then return residual end
        local result = preconditioner(residual)
        local state = assert(tensor.state(result), "linalg.cg preconditioner must return a tensor")
        assert(#state.shape == 1 and state.shape[1] == n,
            "linalg.cg preconditioner must return a vector matching the matrix")
        assert(state.buffer.device == device and state.buffer.dtype == format,
            "linalg.cg preconditioner must return a tensor sharing matrix dtype and device")
        return result
    end
    local x
    if x0 == nil then
        x = tensor.full({ n }, 0, { device = device, dtype = format })
    else
        x = x0
    end
    local residual = x0 == nil and right_hand_side
        or (right_hand_side - apply_matrix(x))
    local residual_squared = dot(residual, residual)
    local rhs_norm = math.sqrt(dot(right_hand_side, right_hand_side))
    local initial_norm = math.sqrt(residual_squared)
    if initial_norm == 0 then return x, 0, 0 end
    if rhs_norm == 0 then rhs_norm = initial_norm end
    local preconditioned = apply_preconditioner(residual)
    local rho = dot(residual, preconditioned)
    assert(rho == rho and rho > 0 and rho < math.huge,
        "linalg.cg preconditioner must be symmetric positive definite")
    local direction = preconditioned
    local iterations, final_residual = 0, initial_norm
    for iteration = 1, max_iterations do
        iterations = iteration
        local product = apply_matrix(direction)
        local denominator = dot(direction, product)
        assert(denominator == denominator and denominator > 0 and denominator < math.huge,
            "linalg.cg matrix must be symmetric positive definite")
        local alpha = rho / denominator
        x = x + direction * alpha
        residual = residual - product * alpha
        local next_squared = dot(residual, residual)
        final_residual = math.sqrt(next_squared)
        if final_residual <= tolerance * rhs_norm then
            residual_squared = next_squared
            break
        end
        local next_preconditioned = apply_preconditioner(residual)
        local next_rho = dot(residual, next_preconditioned)
        assert(next_rho == next_rho and next_rho > 0 and next_rho < math.huge,
            "linalg.cg preconditioner must be symmetric positive definite")
        local beta = next_rho / rho
        direction = next_preconditioned + direction * beta
        preconditioned = next_preconditioned
        residual_squared, rho = next_squared, next_rho
    end
    return x, iterations, final_residual
end

return function(matrix, right_hand_side, options)
    capture.require_eager("linalg.cg")
    replay.reject("linalg.cg")
    local matrix_operator
    local matrix_state
    local batch_shape, batched, batches, batches_count
    local n
    local rhs = require_float_tensor(right_hand_side, "linalg.cg")
    if type(matrix) == "function" then
        assert(#rhs.shape == 1 or (#rhs.shape == 2 and rhs.shape[2] >= 1),
            "linalg.cg matrix-free solver requires a vector or 2D matrix right_hand_side")
        assert(rhs.shape[1] > 0, "linalg.cg matrix-free right_hand_side must be nonempty")
        matrix_operator = matrix
        matrix_state = { buffer = rhs.buffer }
        n, batch_shape, batched, batches = rhs.shape[1], {}, false, 1
    else
        matrix_state = require_float_tensor(matrix, "linalg.cg")
        local rank = #matrix_state.shape
        assert(rank >= 2 and matrix_state.shape[rank - 1] == matrix_state.shape[rank]
            and matrix_state.shape[rank] > 0,
            "linalg.cg matrix must be a nonempty square 2D tensor or batched square matrix on the trailing two dimensions")
        n = matrix_state.shape[rank]
        batch_shape = {}
        for axis = 1, rank - 2 do
            assert(matrix_state.shape[axis] > 0, "linalg.cg batch dimensions must be positive")
            batch_shape[axis] = matrix_state.shape[axis]
        end
        batched = #batch_shape > 0
        batches = 1
        for axis = 1, #batch_shape do batches = batches * batch_shape[axis] end
    end
    local expanded, vector, width = normalize_rhs(right_hand_side, matrix_state, batch_shape, n, "linalg.cg", "right_hand_side")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.cg options must be a table")
    for key in pairs(options) do
        assert(key == "max_iterations" or key == "tolerance" or key == "x0" or key == "preconditioner",
            "unknown linalg.cg option: " .. tostring(key))
    end
    local max_iterations = options.max_iterations == nil and math.max(1, 4 * n) or options.max_iterations
    assert(type(max_iterations) == "number" and max_iterations >= 1 and max_iterations < 2^53
        and max_iterations % 1 == 0, "linalg.cg max_iterations must be a positive exact integer")
    local tolerance = options.tolerance == nil and 1e-6 or options.tolerance
    assert(type(tolerance) == "number" and tolerance > 0 and tolerance < math.huge,
        "linalg.cg tolerance must be positive and finite")
    local preconditioner = options.preconditioner
    local diagonal
    if preconditioner == "jacobi" and matrix_operator ~= nil then
        error("linalg.cg jacobi preconditioner requires a tensor matrix", 2)
    elseif preconditioner == "jacobi" then
        diagonal = linalg_vectors.diagonal(matrix)
        assert(diagonal:isfinite():all():get() and diagonal:min():get() > 0,
            "linalg.cg jacobi preconditioner requires positive finite diagonal")
        if batched then
            local state = tensor.state(diagonal)
            if not require("snowmoon.core.layout").is_contiguous(state) then diagonal = diagonal:contiguous() end
            diagonal = diagonal:reshape({ batches, n })
        end
    elseif preconditioner ~= nil and type(preconditioner) ~= "function" then
        error("linalg.cg preconditioner must be 'jacobi' or a function", 2)
    end
    local expanded_x0, x0_vector, x0_width
    if options.x0 ~= nil then
        local x0_state = assert(tensor.state(options.x0), "linalg.cg x0 must be a tensor")
        assert(x0_state.buffer.device == matrix_state.buffer.device
            and x0_state.buffer.dtype == matrix_state.buffer.dtype,
            "linalg.cg x0 must share dtype and device with the matrix")
        local ok, result, value_vector, value_width = pcall(normalize_rhs, options.x0, matrix_state,
            batch_shape, n, "linalg.cg", "x0")
        if not ok then
            if vector then error("linalg.cg x0 must be a vector matching the matrix", 0) end
            error("linalg.cg x0 must be a matrix matching the matrix", 0)
        end
        expanded_x0, x0_vector, x0_width = result, value_vector, value_width
        assert(x0_vector == vector and (vector or x0_width == width),
            vector and "linalg.cg x0 must be a vector matching the matrix"
                or "linalg.cg x0 must be a matrix matching the matrix")
    end
    local flat_matrix = matrix
    if matrix_operator ~= nil then
        flat_matrix = nil
    elseif batched then
        local state = matrix_state
        if not require("snowmoon.core.layout").is_contiguous(state) then flat_matrix = matrix:contiguous() end
        flat_matrix = flat_matrix:reshape({ batches, n, n })
    end
    local function apply_operator(x)
        local result = matrix_operator(x)
        local state = assert(tensor.state(result), "linalg.cg matrix operator must return a tensor")
        assert(state.buffer.device == matrix_state.buffer.device
            and state.buffer.dtype == matrix_state.buffer.dtype,
            "linalg.cg matrix operator must return a tensor sharing right-hand side dtype and device")
        assert(require("snowmoon.core.layout").same_shape(state.shape, x:shape()),
            "linalg.cg matrix operator must return a tensor matching the input shape")
        return result
    end
    local flat_rhs = flatten_batches(expanded, batched, batches, vector, n, width)
    local flat_x0 = expanded_x0 and flatten_batches(expanded_x0, batched, batches, vector, n, width) or nil
    local function output_shape(last, width_value)
        local shape = {}
        for axis = 1, #batch_shape do shape[axis] = batch_shape[axis] end
        shape[#shape + 1] = last
        if width_value ~= nil then shape[#shape + 1] = width_value end
        return shape
    end
    local total_iterations, max_residual = 0, 0
    local function record(iterations, residual)
        if iterations > total_iterations then total_iterations = iterations end
        if residual > max_residual then max_residual = residual end
    end
    local function apply_for(batch)
        if preconditioner == nil then return nil end
        if type(preconditioner) == "function" then return preconditioner end
        local row = batched and diagonal:select(1, batch) or diagonal
        return function(residual) return residual / row end
    end
    local matrix_at = function(batch)
        if matrix_operator ~= nil then return apply_operator end
        local value = batched and flat_matrix:select(1, batch) or flat_matrix
        return function(x) return registry.call("matmul", value, x) end
    end
    if vector then
        local rhs_at = function(batch)
            if batched then return flat_rhs:select(1, batch) end
            return flat_rhs
        end
        local x0_at = function(batch)
            if flat_x0 == nil then return nil end
            if batched then return flat_x0:select(1, batch) end
            return flat_x0
        end
        local solutions = {}
        for batch = 1, batches do
            local solution, iterations, residual = solve_vector(matrix_at(batch), rhs_at(batch), x0_at(batch),
                apply_for(batch), max_iterations, tolerance, matrix_state.buffer.device, matrix_state.buffer.dtype)
            record(iterations, residual)
            solutions[batch] = solution
        end
        local result = batched and joining.stack(solutions, 1) or solutions[1]
        if batched then result = result:reshape(output_shape(n)) end
        return result, total_iterations, max_residual
    end
    local rhs_matrix = flat_rhs
    local x0_matrix = flat_x0
    local solutions = {}
    for batch = 1, batches do
        local matrix_batch = matrix_at(batch)
        local batch_rhs = batched and rhs_matrix:select(1, batch) or rhs_matrix
        local columns = {}
        for column = 1, width do
            local rhs_column = batch_rhs:select(2, column)
            local x0_column = nil
            if x0_matrix ~= nil then
                local x0_batch = batched and x0_matrix:select(1, batch) or x0_matrix
                x0_column = x0_batch:select(2, column)
            end
            local solution, iterations, residual = solve_vector(matrix_batch, rhs_column, x0_column,
                apply_for(batch), max_iterations, tolerance, matrix_state.buffer.device, matrix_state.buffer.dtype)
            record(iterations, residual)
            columns[column] = solution
        end
        local stack = joining.stack(columns, 2)
        if not batched then return stack, total_iterations, max_residual end
        solutions[batch] = stack
    end
    local result = joining.stack(solutions, 1):reshape(output_shape(n, width))
    return result, total_iterations, max_residual
end
