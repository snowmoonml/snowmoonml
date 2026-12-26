-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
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

local function validate_vector(value, size, state, label, name)
    local vector = assert(tensor.state(value), name .. " " .. label .. " must be a tensor")
    assert(#vector.shape == 1 and vector.shape[1] == size,
        name .. " " .. label .. " must be a vector matching the matrix")
    assert(vector.buffer.device == state.buffer.device and vector.buffer.dtype == state.buffer.dtype,
        name .. " " .. label .. " must share dtype and device with the matrix")
    return vector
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

function iterative.bicgstab(matrix, right_hand_side, options)
    capture.require_eager("linalg.bicgstab")
    replay.reject("linalg.bicgstab")
    local matrix_state = require_float_tensor(matrix, "linalg.bicgstab")
    local rhs_state = require_float_tensor(right_hand_side, "linalg.bicgstab")
    assert(#matrix_state.shape == 2 and matrix_state.shape[1] == matrix_state.shape[2]
        and matrix_state.shape[1] > 0, "linalg.bicgstab matrix must be a nonempty square 2D tensor")
    local size = matrix_state.shape[1]
    assert(#rhs_state.shape == 1 and rhs_state.shape[1] == size,
        "linalg.bicgstab right_hand_side must be a vector matching the matrix")
    assert(matrix_state.buffer.device == rhs_state.buffer.device
        and matrix_state.buffer.dtype == rhs_state.buffer.dtype,
        "linalg.bicgstab inputs must share dtype and device")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.bicgstab options must be a table")
    for key in pairs(options) do
        assert(key == "max_iterations" or key == "tolerance" or key == "x0" or key == "preconditioner",
            "unknown linalg.bicgstab option: " .. tostring(key))
    end
    local max_iterations = options.max_iterations == nil and math.max(1, 4 * size) or options.max_iterations
    assert(type(max_iterations) == "number" and max_iterations >= 1 and max_iterations < 2^53
        and max_iterations % 1 == 0, "linalg.bicgstab max_iterations must be a positive exact integer")
    local tolerance = options.tolerance == nil and 1e-6 or options.tolerance
    assert(type(tolerance) == "number" and tolerance > 0 and tolerance < math.huge,
        "linalg.bicgstab tolerance must be positive and finite")
    local preconditioner, apply_preconditioner = options.preconditioner
    if preconditioner == nil then
        apply_preconditioner = function(residual) return residual end
    elseif preconditioner == "jacobi" then
        local diagonal = linalg_vectors.diagonal(matrix)
        assert(diagonal:isfinite():all():get() and diagonal:abs():min():get() > 0,
            "linalg.bicgstab jacobi preconditioner requires nonzero finite diagonal")
        apply_preconditioner = function(residual) return residual / diagonal end
    elseif type(preconditioner) == "function" then
        apply_preconditioner = function(residual)
            local result = preconditioner(residual)
            local state = assert(tensor.state(result), "linalg.bicgstab preconditioner must return a tensor")
            assert(#state.shape == 1 and state.shape[1] == size,
                "linalg.bicgstab preconditioner must return a vector matching the matrix")
            assert(state.buffer.device == matrix_state.buffer.device
                and state.buffer.dtype == matrix_state.buffer.dtype,
                "linalg.bicgstab preconditioner must return a tensor sharing matrix dtype and device")
            return result
        end
    else
        error("linalg.bicgstab preconditioner must be 'jacobi' or a function", 2)
    end
    local device, format = matrix_state.buffer.device, matrix_state.buffer.dtype
    local function finite(value, label)
        assert(value == value and math.abs(value) < math.huge,
            "linalg.bicgstab breakdown: " .. label .. " is non-finite")
        return value
    end
    local x
    if options.x0 == nil then
        x = tensor.full({ size }, 0, { device = device, dtype = format })
    else
        validate_vector(options.x0, size, matrix_state, "x0", "linalg.bicgstab")
        x = options.x0
    end
    local residual = options.x0 == nil and right_hand_side
        or (right_hand_side - registry.call("matmul", matrix, x))
    local initial_norm = norm(residual, "linalg.bicgstab")
    local rhs_norm = norm(right_hand_side, "linalg.bicgstab")
    if initial_norm == 0 then return x, 0, 0 end
    if rhs_norm == 0 then rhs_norm = initial_norm end
    if initial_norm <= tolerance * rhs_norm then return x, 0, initial_norm end
    -- Scale extreme residuals before using them in products in the input dtype.
    local lower, upper = 2^-56, 2^56
    if format == "float64" then lower, upper = 2^-500, 2^500 end
    local residual_scale = 1
    if initial_norm < lower or initial_norm > upper then
        residual_scale = initial_norm
        residual = residual / residual_scale
    end
    local threshold = tolerance * (rhs_norm / residual_scale)
    local shadow = residual
    local correction = tensor.full({ size }, 0, { device = device, dtype = format })
    local vector = tensor.full({ size }, 0, { device = device, dtype = format })
    local direction
    local rho_old, alpha, omega = 1, 1, 1
    local iterations = 0
    for iteration = 1, max_iterations do
        iterations = iteration
        local rho = finite(dot(shadow, residual), "rho")
        assert(rho ~= 0, "linalg.bicgstab breakdown: rho is zero")
        if iteration == 1 then
            direction = residual
        else
            assert(omega ~= 0, "linalg.bicgstab breakdown: omega is zero")
            local beta = finite((rho / rho_old) * (alpha / omega), "beta")
            direction = residual + (direction - vector * omega) * beta
        end
        local preconditioned = apply_preconditioner(direction)
        vector = registry.call("matmul", matrix, preconditioned)
        local denominator = finite(dot(shadow, vector), "shadow residual dot product")
        assert(denominator ~= 0, "linalg.bicgstab breakdown: shadow residual dot product is zero")
        alpha = finite(rho / denominator, "alpha")
        local intermediate = residual - vector * alpha
        local intermediate_norm = norm(intermediate, "linalg.bicgstab")
        if intermediate_norm <= threshold then
            correction = correction + preconditioned * alpha
            break
        end
        local intermediate_preconditioned = apply_preconditioner(intermediate)
        local product = registry.call("matmul", matrix, intermediate_preconditioned)
        local product_squared = finite(dot(product, product), "product squared norm")
        if product_squared == 0 then
            error("linalg.bicgstab breakdown: product squared norm is zero", 0)
        end
        omega = finite(dot(product, intermediate) / product_squared, "omega")
        correction = correction + preconditioned * alpha + intermediate_preconditioned * omega
        residual = intermediate - product * omega
        if norm(residual, "linalg.bicgstab") <= threshold then break end
        assert(omega ~= 0, "linalg.bicgstab breakdown: omega is zero")
        rho_old = rho
    end
    x = x + correction * residual_scale
    local final_residual = norm(right_hand_side:detach()
        - registry.call("matmul", matrix:detach(), x:detach()), "linalg.bicgstab")
    return x, iterations, final_residual
end


function iterative.gmres(matrix, right_hand_side, options)
    capture.require_eager("linalg.gmres")
    replay.reject("linalg.gmres")
    local matrix_state = require_float_tensor(matrix, "linalg.gmres")
    local rhs_state = require_float_tensor(right_hand_side, "linalg.gmres")
    assert(#matrix_state.shape == 2 and matrix_state.shape[1] == matrix_state.shape[2]
        and matrix_state.shape[1] > 0, "linalg.gmres matrix must be a nonempty square 2D tensor")
    local size = matrix_state.shape[1]
    assert(#rhs_state.shape == 1 and rhs_state.shape[1] == size,
        "linalg.gmres right_hand_side must be a vector matching the matrix")
    assert(matrix_state.buffer.device == rhs_state.buffer.device
        and matrix_state.buffer.dtype == rhs_state.buffer.dtype,
        "linalg.gmres inputs must share dtype and device")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.gmres options must be a table")
    for key in pairs(options) do
        assert(key == "max_iterations" or key == "tolerance" or key == "x0" or key == "preconditioner"
            or key == "restart", "unknown linalg.gmres option: " .. tostring(key))
    end
    local max_iterations = options.max_iterations == nil and math.max(1, 4 * size) or options.max_iterations
    assert(type(max_iterations) == "number" and max_iterations >= 1 and max_iterations < 2^53
        and max_iterations % 1 == 0, "linalg.gmres max_iterations must be a positive exact integer")
    local restart = options.restart == nil and math.min(size, 20) or options.restart
    assert(type(restart) == "number" and restart >= 1 and restart < 2^53
        and restart % 1 == 0, "linalg.gmres restart must be a positive exact integer")
    local tolerance = options.tolerance == nil and 1e-6 or options.tolerance
    assert(type(tolerance) == "number" and tolerance > 0 and tolerance < math.huge,
        "linalg.gmres tolerance must be positive and finite")
    local preconditioner, apply_preconditioner = options.preconditioner
    if preconditioner == nil then
        apply_preconditioner = function(residual) return residual end
    elseif preconditioner == "jacobi" then
        local diagonal = linalg_vectors.diagonal(matrix)
        assert(diagonal:isfinite():all():get() and diagonal:abs():min():get() > 0,
            "linalg.gmres jacobi preconditioner requires nonzero finite diagonal")
        apply_preconditioner = function(residual) return residual / diagonal end
    elseif type(preconditioner) == "function" then
        apply_preconditioner = function(residual)
            local result = preconditioner(residual)
            local state = assert(tensor.state(result), "linalg.gmres preconditioner must return a tensor")
            assert(#state.shape == 1 and state.shape[1] == size,
                "linalg.gmres preconditioner must return a vector matching the matrix")
            assert(state.buffer.device == matrix_state.buffer.device
                and state.buffer.dtype == matrix_state.buffer.dtype,
                "linalg.gmres preconditioner must return a tensor sharing matrix dtype and device")
            return result
        end
    else
        error("linalg.gmres preconditioner must be 'jacobi' or a function", 2)
    end
    local device, format = matrix_state.buffer.device, matrix_state.buffer.dtype
    local function finite(value, label)
        assert(value == value and math.abs(value) < math.huge,
            "linalg.gmres breakdown: " .. label .. " is non-finite")
        return value
    end
    local x
    if options.x0 == nil then
        x = tensor.full({ size }, 0, { device = device, dtype = format })
    else
        validate_vector(options.x0, size, matrix_state, "x0", "linalg.gmres")
        x = options.x0
    end
    local residual = options.x0 == nil and right_hand_side
        or (right_hand_side - registry.call("matmul", matrix, x))
    local initial_norm = norm(residual, "linalg.gmres")
    local rhs_norm = norm(right_hand_side, "linalg.gmres")
    if initial_norm == 0 then return x, 0, 0 end
    if rhs_norm == 0 then rhs_norm = initial_norm end
    if initial_norm <= tolerance * rhs_norm then return x, 0, initial_norm end
    local iterations, final_residual = 0, initial_norm
    while iterations < max_iterations do
        local count = math.min(size, restart, max_iterations - iterations)
        local beta = final_residual
        if beta == 0 then final_residual = 0 break end
        local basis = { residual / beta }
        local hessenberg, cosines, sines, rhs_rotated = {}, {}, {}, { beta }
        local k = 0
        for column = 1, count do
            iterations = iterations + 1
            local vector = basis[column]
            local preconditioned = apply_preconditioner(vector)
            local work = registry.call("matmul", matrix, preconditioned)
            hessenberg[column] = hessenberg[column] or {}
            for row = 1, column do
                local value = finite(dot(work, basis[row]), "Arnoldi inner product")
                hessenberg[row][column] = value
                work = work - basis[row] * value
            end
            local next_norm = norm(work, "linalg.gmres")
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
            if math.abs(rhs_rotated[column + 1] or 0) <= tolerance * rhs_norm then break end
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
                "linalg.gmres breakdown: singular Hessenberg matrix")
            coefficients[row] = sum / diagonal
        end
        local update
        for row = 1, k do
            local part = basis[row] * coefficients[row]
            update = update and update + part or part
        end
        x = x + apply_preconditioner(update)
        residual = right_hand_side - registry.call("matmul", matrix, x)
        final_residual = norm(residual, "linalg.gmres")
        if final_residual <= tolerance * rhs_norm then break end
    end
    return x, iterations, final_residual
end

return iterative
