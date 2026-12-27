-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local linalg_vectors = require("snowmoon.ops.composites.linalg_vectors")

local iterative = {}

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

local function scalar_dot(left, right)
    return (left * right):sum():get()
end

local function dot(left, right)
    return scalar_dot(left:detach(), right:detach())
end

local function norm(vector, name)
    vector = vector:detach()
    local scale = vector:abs():max():get()
    assert(scale >= 0 and scale < math.huge, name .. " produced a non-finite residual")
    if scale == 0 then return 0 end
    local scaled = vector / scale
    local result = scale * math.sqrt(scalar_dot(scaled, scaled))
    assert(result >= 0 and result < math.huge, name .. " produced a non-finite residual")
    return result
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
        assert(shape[1] == 1 or shape[1] == batch_shape[b],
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
    if not layout.is_contiguous(tensor.state(packed)) then packed = packed:contiguous() end
    if vector then return packed:reshape({ batches, n }) end
    return packed:reshape({ batches, n, width })
end

local function output_shape(batch_shape, last, width_value)
    local shape = {}
    for axis = 1, #batch_shape do shape[axis] = batch_shape[axis] end
    shape[#shape + 1] = last
    if width_value ~= nil then shape[#shape + 1] = width_value end
    return shape
end

local function prepare(context, matrix, right_hand_side, options, name, defaults)
    capture.require_eager("linalg." .. name)
    replay.reject("linalg." .. name)
    local matrix_operator
    local matrix_state
    local batch_shape, batched, batches, n
    local rhs_basic = require_float_tensor(right_hand_side, "linalg." .. name)
    if type(matrix) == "function" then
        assert(#rhs_basic.shape == 1 or (#rhs_basic.shape == 2 and rhs_basic.shape[2] >= 1),
            "linalg." .. name .. " matrix-free solver requires a vector or 2D matrix right_hand_side")
        assert(rhs_basic.shape[1] > 0, "linalg." .. name .. " matrix-free right_hand_side must be nonempty")
        matrix_operator = matrix
        matrix_state = { buffer = rhs_basic.buffer }
        n, batch_shape, batched, batches = rhs_basic.shape[1], {}, false, 1
    else
        matrix_state = require_float_tensor(matrix, "linalg." .. name)
        local rank = #matrix_state.shape
        assert(rank >= 2 and matrix_state.shape[rank - 1] == matrix_state.shape[rank]
            and matrix_state.shape[rank] > 0,
            "linalg." .. name .. " matrix must be a nonempty square 2D tensor or batched square matrix on the trailing two dimensions")
        n = matrix_state.shape[rank]
        batch_shape = {}
        for axis = 1, rank - 2 do
            assert(matrix_state.shape[axis] > 0, "linalg." .. name .. " batch dimensions must be positive")
            batch_shape[axis] = matrix_state.shape[axis]
        end
        batched = #batch_shape > 0
        batches = 1
        for axis = 1, #batch_shape do batches = batches * batch_shape[axis] end
    end
    local expanded, vector, width = normalize_rhs(right_hand_side, matrix_state, batch_shape, n,
        "linalg." .. name, "right_hand_side")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg." .. name .. " options must be a table")
    for key in pairs(options) do
        assert(defaults.allowed[key], "unknown linalg." .. name .. " option: " .. tostring(key))
    end
    local max_iterations = options.max_iterations == nil and math.max(1, 4 * n) or options.max_iterations
    assert(type(max_iterations) == "number" and max_iterations >= 1 and max_iterations < 2^53
        and max_iterations % 1 == 0, "linalg." .. name .. " max_iterations must be a positive exact integer")
    local tolerance = options.tolerance == nil and 1e-6 or options.tolerance
    assert(type(tolerance) == "number" and tolerance > 0 and tolerance < math.huge,
        "linalg." .. name .. " tolerance must be positive and finite")
    local restart
    if defaults.restart then
        restart = options.restart == nil and math.min(n, 20) or options.restart
        assert(type(restart) == "number" and restart >= 1 and restart < 2^53 and restart % 1 == 0,
            "linalg.gmres restart must be a positive exact integer")
    end
    local preconditioner = options.preconditioner
    local diagonal
    if preconditioner == "jacobi" and matrix_operator ~= nil then
        error("linalg." .. name .. " jacobi preconditioner requires a tensor matrix", 2)
    elseif preconditioner == "jacobi" then
        diagonal = linalg_vectors.diagonal(matrix)
        assert(diagonal:isfinite():all():get() and diagonal:abs():min():get() > 0,
            "linalg." .. name .. " jacobi preconditioner requires nonzero finite diagonal")
        if batched then
            if not layout.is_contiguous(tensor.state(diagonal)) then diagonal = diagonal:contiguous() end
            diagonal = diagonal:reshape({ batches, n })
        end
    elseif preconditioner ~= nil and type(preconditioner) ~= "function" then
        error("linalg." .. name .. " preconditioner must be 'jacobi' or a function", 2)
    end
    local expanded_x0
    if options.x0 ~= nil then
        local x0_state = assert(tensor.state(options.x0), "linalg." .. name .. " x0 must be a tensor")
        assert(x0_state.buffer.device == matrix_state.buffer.device
            and x0_state.buffer.dtype == matrix_state.buffer.dtype,
            "linalg." .. name .. " x0 must share dtype and device with the matrix")
        local ok, result, value_vector, value_width = pcall(normalize_rhs, options.x0, matrix_state,
            batch_shape, n, "linalg." .. name, "x0")
        if not ok then
            if vector then error("linalg." .. name .. " x0 must be a vector matching the matrix", 0) end
            error("linalg." .. name .. " x0 must be a matrix matching the matrix", 0)
        end
        expanded_x0 = result
        assert(value_vector == vector and (vector or value_width == width),
            vector and ("linalg." .. name .. " x0 must be a vector matching the matrix")
                or ("linalg." .. name .. " x0 must be a matrix matching the matrix"))
    end
    local flat_matrix = matrix
    if matrix_operator ~= nil then
        flat_matrix = nil
    elseif batched then
        if not layout.is_contiguous(matrix_state) then flat_matrix = matrix:contiguous() end
        flat_matrix = flat_matrix:reshape({ batches, n, n })
    end
    local function apply_operator(x)
        local result = matrix_operator(x)
        local state = assert(tensor.state(result), "linalg." .. name .. " matrix operator must return a tensor")
        assert(state.buffer.device == matrix_state.buffer.device
            and state.buffer.dtype == matrix_state.buffer.dtype,
            "linalg." .. name .. " matrix operator must return a tensor sharing right-hand side dtype and device")
        assert(layout.same_shape(state.shape, x:shape()),
            "linalg." .. name .. " matrix operator must return a tensor matching the input shape")
        return result
    end
    local flat_rhs = flatten_batches(expanded, batched, batches, vector, n, width)
    local flat_x0 = expanded_x0 and flatten_batches(expanded_x0, batched, batches, vector, n, width) or nil
    local function apply_for(batch)
        if preconditioner == nil then return nil end
        if type(preconditioner) == "function" then return preconditioner end
        local row = batched and diagonal:select(1, batch) or diagonal
        return function(residual) return residual / row end
    end
    local function matrix_at(batch)
        if matrix_operator ~= nil then return apply_operator end
        local value = batched and flat_matrix:select(1, batch) or flat_matrix
        return function(x) return registry.call("matmul", value, x) end
    end
    return {
        name = "linalg." .. name, matrix_state = matrix_state, n = n, batch_shape = batch_shape,
        batched = batched, batches = batches, vector = vector, width = width,
        max_iterations = max_iterations, tolerance = tolerance, restart = restart,
        flat_matrix = flat_matrix, flat_rhs = flat_rhs, flat_x0 = flat_x0,
        matrix_at = matrix_at, apply_for = apply_for,
        device = matrix_state.buffer.device, format = matrix_state.buffer.dtype,
        matrix_free = matrix_operator ~= nil,
    }
end

local function run_batched(context, solve, fixed)
    local total_iterations, max_residual = 0, 0
    local function record(iterations, residual)
        if iterations > total_iterations then total_iterations = iterations end
        if residual > max_residual then max_residual = residual end
    end
    local batches, batched, vector, width = context.batches, context.batched, context.vector, context.width
    local n = context.n
    if vector then
        local solutions = {}
        for batch = 1, batches do
            local rhs = batched and context.flat_rhs:select(1, batch) or context.flat_rhs
            local x0 = nil
            if context.flat_x0 ~= nil then
                x0 = batched and context.flat_x0:select(1, batch) or context.flat_x0
            end
            local solution, iterations, residual = solve(context.matrix_at(batch), rhs, x0,
                context.apply_for(batch), context)
            record(iterations, residual)
            solutions[batch] = solution
        end
        local result = batched and joining.stack(solutions, 1) or solutions[1]
        if batched then result = result:reshape(output_shape(context.batch_shape, n)) end
        return result, total_iterations, max_residual
    end
    local solutions = {}
    for batch = 1, batches do
        local matrix_batch = context.matrix_at(batch)
        local batch_rhs = batched and context.flat_rhs:select(1, batch) or context.flat_rhs
        local batch_x0 = nil
        if context.flat_x0 ~= nil then
            batch_x0 = batched and context.flat_x0:select(1, batch) or context.flat_x0
        end
        local columns = {}
        for column = 1, width do
            local x0_column = batch_x0 and batch_x0:select(2, column) or nil
            local solution, iterations, residual = solve(matrix_batch, batch_rhs:select(2, column),
                x0_column, context.apply_for(batch), context)
            record(iterations, residual)
            columns[column] = solution
        end
        local stack = joining.stack(columns, 2)
        if not batched then return stack, total_iterations, max_residual end
        solutions[batch] = stack
    end
    local result = joining.stack(solutions, 1):reshape(output_shape(context.batch_shape, n, width))
    return result, total_iterations, max_residual
end

local function make_preconditioner(name, n, device, format, apply)
    if apply == nil then return function(residual) return residual end end
    return function(residual)
        local result = apply(residual)
        local state = assert(tensor.state(result), name .. " preconditioner must return a tensor")
        assert(#state.shape == 1 and state.shape[1] == n,
            name .. " preconditioner must return a vector matching the matrix")
        assert(state.buffer.device == device and state.buffer.dtype == format,
            name .. " preconditioner must return a tensor sharing matrix dtype and device")
        return result
    end
end

local function solve_bicgstab(apply_matrix, right_hand_side, x0, apply, context)
    local name, n = context.name, context.n
    local device, format = context.device, context.format
    local apply_preconditioner = make_preconditioner(name, n, device, format, apply)
    local function finite(value, label)
        assert(value == value and math.abs(value) < math.huge,
            name .. " breakdown: " .. label .. " is non-finite")
        return value
    end
    local x
    if x0 == nil then
        x = tensor.full({ n }, 0, { device = device, dtype = format })
    else
        x = x0
    end
    local residual = x0 == nil and right_hand_side
        or (right_hand_side - apply_matrix(x))
    local initial_norm = norm(residual, name)
    local rhs_norm = norm(right_hand_side, name)
    if initial_norm == 0 then return x, 0, 0 end
    if rhs_norm == 0 then rhs_norm = initial_norm end
    if initial_norm <= context.tolerance * rhs_norm then return x, 0, initial_norm end
    local lower, upper = 2^-56, 2^56
    if format == "float64" then lower, upper = 2^-500, 2^500 end
    local residual_scale = 1
    if initial_norm < lower or initial_norm > upper then
        residual_scale = initial_norm
        residual = residual / residual_scale
    end
    local threshold = context.tolerance * (rhs_norm / residual_scale)
    local shadow = residual
    local correction = tensor.full({ n }, 0, { device = device, dtype = format })
    local vector = tensor.full({ n }, 0, { device = device, dtype = format })
    local direction
    local rho_old, alpha, omega = 1, 1, 1
    local iterations = 0
    for iteration = 1, context.max_iterations do
        iterations = iteration
        local rho = finite(dot(shadow, residual), "rho")
        assert(rho ~= 0, name .. " breakdown: rho is zero")
        if iteration == 1 then
            direction = residual
        else
            assert(omega ~= 0, name .. " breakdown: omega is zero")
            local beta = finite((rho / rho_old) * (alpha / omega), "beta")
            direction = residual + (direction - vector * omega) * beta
        end
        local preconditioned = apply_preconditioner(direction)
        vector = apply_matrix(preconditioned)
        local denominator = finite(dot(shadow, vector), "shadow residual dot product")
        assert(denominator ~= 0, name .. " breakdown: shadow residual dot product is zero")
        alpha = finite(rho / denominator, "alpha")
        local intermediate = residual - vector * alpha
        local intermediate_norm = norm(intermediate, name)
        if intermediate_norm <= threshold then
            correction = correction + preconditioned * alpha
            break
        end
        local intermediate_preconditioned = apply_preconditioner(intermediate)
        local product = apply_matrix(intermediate_preconditioned)
        local product_squared = finite(dot(product, product), "product squared norm")
        if product_squared == 0 then
            error(name .. " breakdown: product squared norm is zero", 0)
        end
        omega = finite(dot(product, intermediate) / product_squared, "omega")
        correction = correction + preconditioned * alpha + intermediate_preconditioned * omega
        residual = intermediate - product * omega
        if norm(residual, name) <= threshold then break end
        assert(omega ~= 0, name .. " breakdown: omega is zero")
        rho_old = rho
    end
    x = x + correction * residual_scale
    local final_residual = norm(right_hand_side:detach() - apply_matrix(x:detach()), name)
    return x, iterations, final_residual
end

function iterative.bicgstab(matrix, right_hand_side, options)
    local context = prepare(nil, matrix, right_hand_side, options, "bicgstab", {
        allowed = { max_iterations = true, tolerance = true, x0 = true, preconditioner = true },
    })
    return run_batched(context, solve_bicgstab)
end

local function solve_gmres(apply_matrix, right_hand_side, x0, apply, context)
    local name, n = context.name, context.n
    local device, format = context.device, context.format
    local apply_preconditioner = make_preconditioner(name, n, device, format, apply)
    local function finite(value, label)
        assert(value == value and math.abs(value) < math.huge,
            name .. " breakdown: " .. label .. " is non-finite")
        return value
    end
    local x
    if x0 == nil then
        x = tensor.full({ n }, 0, { device = device, dtype = format })
    else
        x = x0
    end
    local residual = x0 == nil and right_hand_side
        or (right_hand_side - apply_matrix(x))
    local initial_norm = norm(residual, name)
    local rhs_norm = norm(right_hand_side, name)
    if initial_norm == 0 then return x, 0, 0 end
    if rhs_norm == 0 then rhs_norm = initial_norm end
    if initial_norm <= context.tolerance * rhs_norm then return x, 0, initial_norm end
    local iterations, final_residual = 0, initial_norm
    while iterations < context.max_iterations do
        local count = math.min(n, context.restart, context.max_iterations - iterations)
        local beta = final_residual
        if beta == 0 then final_residual = 0 break end
        local basis = { residual / beta }
        local hessenberg, cosines, sines, rhs_rotated = {}, {}, {}, { beta }
        local k = 0
        for column = 1, count do
            iterations = iterations + 1
            local vector = basis[column]
            local preconditioned = apply_preconditioner(vector)
            local work = apply_matrix(preconditioned)
            hessenberg[column] = hessenberg[column] or {}
            for row = 1, column do
                local value = finite(dot(work, basis[row]), "Arnoldi inner product")
                hessenberg[row][column] = value
                work = work - basis[row] * value
            end
            local next_norm = norm(work, name)
            hessenberg[column + 1] = hessenberg[column + 1] or {}
            hessenberg[column + 1][column] = next_norm
            if next_norm > 0 then basis[column + 1] = work / next_norm end
            for row = 1, column - 1 do
                local upper = hessenberg[row][column]
                local lower = hessenberg[row + 1][column]
                hessenberg[row][column] = cosines[row] * upper + sines[row] * lower
                hessenberg[row + 1][column] = -sines[row] * upper + cosines[row] * lower
            end
            local diagonal, subdiagonal = hessenberg[column][column], hessenberg[column + 1][column]
            local scale = math.max(math.abs(diagonal), math.abs(subdiagonal))
            if scale == 0 then
                cosines[column], sines[column] = 1, 0
            else
                local first, second = diagonal / scale, subdiagonal / scale
                local rotation_norm = math.sqrt(first * first + second * second)
                cosines[column], sines[column] = first / rotation_norm, second / rotation_norm
            end
            hessenberg[column][column] = cosines[column] * diagonal + sines[column] * subdiagonal
            hessenberg[column + 1][column] = 0
            local previous = rhs_rotated[column] or 0
            rhs_rotated[column] = cosines[column] * previous
            rhs_rotated[column + 1] = -sines[column] * previous
            k = column
            if math.abs(rhs_rotated[column + 1] or 0) <= context.tolerance * rhs_norm then break end
            if next_norm == 0 then break end
        end
        local coefficients = {}
        for row = k, 1, -1 do
            local sum = rhs_rotated[row] or 0
            for column = row + 1, k do
                sum = sum - (hessenberg[row][column] or 0) * coefficients[column]
            end
            local diagonal = hessenberg[row][row] or 0
            assert(diagonal == diagonal and math.abs(diagonal) < math.huge and diagonal ~= 0,
                name .. " breakdown: singular Hessenberg matrix")
            coefficients[row] = sum / diagonal
        end
        local update
        for row = 1, k do
            local part = basis[row] * coefficients[row]
            update = update and update + part or part
        end
        x = x + apply_preconditioner(update)
        residual = right_hand_side - apply_matrix(x)
        final_residual = norm(residual, name)
        if final_residual <= context.tolerance * rhs_norm then break end
    end
    return x, iterations, final_residual
end

function iterative.gmres(matrix, right_hand_side, options)
    local context = prepare(nil, matrix, right_hand_side, options, "gmres", {
        restart = true,
        allowed = { max_iterations = true, tolerance = true, x0 = true, preconditioner = true,
            restart = true },
    })
    return run_batched(context, solve_gmres)
end

return iterative
