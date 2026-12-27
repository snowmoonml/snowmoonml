-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local tolerance = device == "cuda" and 3e-4 or 1e-6
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end

local matrix = tensor({ 4, 1, 2, 3, 5, -1, 0, 2, 6 }, { 3, 3 })
local rhs = tensor({ 1, 2, 3 }, { 3 })
local expected = sm.linalg.solve(matrix, rhs)
local solution, iterations, residual = sm.linalg.gmres(matrix, rhs)
check.tensor(solution, { 3 }, expected:to_table({ flat = true }), tolerance)
assert(iterations >= 1 and iterations <= 12 and residual <= 1e-6 * sm.linalg.vector_norm(rhs):get() + 1e-5)
assert(sm.gmres == sm.linalg.gmres)
check.tensor(matrix:gmres(rhs), { 3 }, solution:to_table({ flat = true }), 1e-5)

local diagonal = tensor({ 2, 0, 0, 0, 4, 0, 0, 0, 5 }, { 3, 3 })
local diagonal_rhs = tensor({ 4, 8, 15 }, { 3 })
local diagonal_solution, diagonal_iterations = sm.linalg.gmres(diagonal, diagonal_rhs)
check.tensor(diagonal_solution, { 3 }, { 2, 2, 3 }, tolerance)
assert(diagonal_iterations >= 1 and diagonal_iterations <= 3)
local zero = tensor({ 0, 0, 0 }, { 3 })
local zero_solution, zero_iterations, zero_residual = sm.linalg.gmres(diagonal, zero)
check.tensor(zero_solution, { 3 }, { 0, 0, 0 }, 0)
assert(zero_iterations == 0 and zero_residual == 0)

local limited, count, limited_residual = sm.linalg.gmres(matrix, rhs, { max_iterations = 1, tolerance = 1e-12 })
assert(count == 1 and limited_residual > 0 and limited:shape()[1] == 3)

check.fails("nonempty square 2D tensor", function()
    sm.linalg.gmres(tensor({ 1, 2, 3 }, { 3 }), rhs)
end)
check.fails("matching the matrix", function()
    sm.linalg.gmres(matrix, tensor({ 1 }, { 1 }))
end)
check.fails("must be a positive exact integer", function()
    sm.linalg.gmres(matrix, rhs, { max_iterations = 0 })
end)
check.fails("restart must be a positive exact integer", function()
    sm.linalg.gmres(matrix, rhs, { restart = 0 })
end)
check.fails("must be positive and finite", function()
    sm.linalg.gmres(matrix, rhs, { tolerance = 0 })
end)
check.fails("unknown linalg.gmres option", function()
    sm.linalg.gmres(matrix, rhs, { method = "cg" })
end)
check.fails("preconditioner must be 'jacobi' or a function", function()
    sm.linalg.gmres(matrix, rhs, { preconditioner = "ilu" })
end)
check.fails("unavailable inside sm.jit", function()
    sm.jit(function(m, b) return sm.linalg.gmres(m, b) end)(matrix, rhs)
end)
check.fails("x0 must be a vector matching the matrix", function()
    sm.linalg.gmres(matrix, rhs, { x0 = tensor({ 1 }, { 1 }) })
end)
check.fails("x0 must share dtype and device with the matrix", function()
    sm.linalg.gmres(matrix, rhs, { x0 = tensor({ 1, 2, 3 }, { 3 }, "float64") })
end)
check.fails("jacobi preconditioner requires nonzero finite diagonal", function()
    sm.linalg.gmres(tensor({ 1, 0, 0, 0 }, { 2, 2 }), tensor({ 1, 1 }, { 2 }), { preconditioner = "jacobi" })
end)
check.fails("preconditioner must return a vector matching the matrix", function()
    sm.linalg.gmres(matrix, rhs, { preconditioner = function() return tensor({ 1 }, { 1 }) end })
end)
check.fails("singular Hessenberg matrix", function()
    sm.linalg.gmres(tensor({ 0, 0, 0, 0 }, { 2, 2 }), tensor({ 1, 2 }, { 2 }))
end)

do
    local initial = tensor({ 0.1, 0.2, 0.3 }, { 3 })
    local warm, warm_iterations, warm_residual = sm.linalg.gmres(matrix, rhs, { x0 = initial })
    check.tensor(warm, { 3 }, expected:to_table({ flat = true }), tolerance)
    assert(warm_iterations <= iterations and warm_residual <= 1e-6 * sm.linalg.vector_norm(rhs):get() + 1e-5)
    local exact_solution, exact_iterations, exact_residual = sm.linalg.gmres(matrix, rhs, { x0 = expected })
    check.tensor(exact_solution, { 3 }, expected:to_table({ flat = true }), tolerance)
    assert(exact_iterations == 0 and exact_residual <= (device == "cuda" and 1e-4 or 1e-12))
end

do
    local nonsymmetric = tensor({ 4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 100 }, { 4, 4 })
    local b = tensor({ 1, 2, 3, 4 }, { 4 })
    local exact = sm.linalg.solve(nonsymmetric, b)
    local plain, plain_iterations = sm.linalg.gmres(nonsymmetric, b, { tolerance = 1e-10 })
    check.tensor(plain, { 4 }, exact:to_table({ flat = true }), device == "cuda" and 1e-3 or 1e-5)
    local restarted, restarted_iterations = sm.linalg.gmres(nonsymmetric, b,
        { tolerance = 1e-10, restart = 2 })
    check.tensor(restarted, { 4 }, exact:to_table({ flat = true }), device == "cuda" and 1e-3 or 1e-5)
    assert(restarted_iterations > 0 and restarted_iterations <= 16)
    local jacobi, jacobi_iterations = sm.linalg.gmres(nonsymmetric, b,
        { tolerance = 1e-10, preconditioner = "jacobi" })
    check.tensor(jacobi, { 4 }, exact:to_table({ flat = true }), device == "cuda" and 1e-3 or 1e-5)
    assert(jacobi_iterations <= plain_iterations)
    local diagonal = nonsymmetric:diagonal()
    local custom, custom_iterations = sm.linalg.gmres(nonsymmetric, b,
        { tolerance = 1e-10, preconditioner = function(r) return r / diagonal end })
    assert(custom_iterations == jacobi_iterations)
    local gradient = sm.grad(function(rhs_value)
        return sm.linalg.gmres(nonsymmetric, rhs_value, { tolerance = 1e-10 }):sum()
    end)(b)
    local expected_gradient = sm.linalg.solve(nonsymmetric:transpose(1, 2), sm.ones({ 4 }, { device = device }))
    check.tensor(gradient, { 4 }, expected_gradient:to_table({ flat = true }), device == "cuda" and 5e-4 or 2e-4)
end

do
    local matrix64 = tensor({ 4, 1, 2, 3 }, { 2, 2 }, "float64")
    local rhs64 = tensor({ 1, 2 }, { 2 }, "float64")
    local solution64 = sm.linalg.gmres(matrix64, rhs64)
    assert(solution64:dtype() == "float64")
    check.tensor(solution64, { 2 }, sm.linalg.solve(matrix64, rhs64):to_table({ flat = true }), 1e-12)
end

for _, case in ipairs({
    { "float32", 1e-26 }, { "float32", 1e25 },
    { "float64", 1e-200 }, { "float64", 1e200 },
}) do
    local dtype, scale = case[1], case[2]
    local identity = tensor({ 1, 0, 0, 1 }, { 2, 2 }, dtype)
    local extreme = tensor({ scale, -scale }, { 2 }, dtype)
    local solved, count, error_norm = sm.linalg.gmres(identity, extreme)
    assert(count > 0 and error_norm < 1e-5 * scale)
    assert(math.abs(solved:get(1) / scale - 1) < 1e-5)
    assert(math.abs(solved:get(2) / scale + 1) < 1e-5)
end


do
    local batched = tensor({ 4, 1, 2, 3, 5, 2, 1, 4 }, { 2, 2, 2 })
    local batched_rhs = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local batched_solution, batched_iterations, batched_residual =
        sm.linalg.gmres(batched, batched_rhs)
    assert(table.concat(batched_solution:shape(), "x") == "2x2")
    local expected_batched = sm.linalg.solve(batched, batched_rhs)
    check.tensor(batched_solution, { 2, 2 }, expected_batched:to_table({ flat = true }), tolerance)
    assert(batched_iterations >= 1 and batched_iterations <= 8 and batched_residual <= 1e-5)
    local jacobi = sm.linalg.gmres(batched, batched_rhs, { preconditioner = "jacobi" })
    check.tensor(jacobi, { 2, 2 }, expected_batched:to_table({ flat = true }), tolerance)
    local shared = sm.linalg.gmres(batched, tensor({ 1, 2 }, { 2 }))
    for batch = 1, 2 do
        local solved = sm.linalg.solve(batched:select(1, batch), tensor({ 1, 2 }, { 2 }))
        check.tensor(shared:select(1, batch), { 2 }, solved:to_table({ flat = true }), tolerance)
    end
    local matrix_rhs = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })
    local matrix_solution = sm.linalg.gmres(batched, matrix_rhs)
    local expected_matrix = sm.linalg.solve(batched, matrix_rhs)
    check.tensor(matrix_solution, { 2, 2, 2 }, expected_matrix:to_table({ flat = true }), tolerance)
    local shared_matrix = sm.linalg.gmres(batched, tensor({ 1, 2, 3, 4 }, { 1, 2, 2 }))
    assert(table.concat(shared_matrix:shape(), "x") == "2x2x2")
    for batch = 1, 2 do
        local expected_row = sm.linalg.solve(batched:select(1, batch), tensor({ 1, 2, 3, 4 }, { 2, 2 }))
        check.tensor(shared_matrix:select(1, batch), { 2, 2 },
            expected_row:to_table({ flat = true }), tolerance)
    end
    local exact = sm.linalg.solve(batched, batched_rhs)
    local exact_solution, exact_iterations, exact_residual = sm.linalg.gmres(batched, batched_rhs,
        { x0 = exact })
    check.tensor(exact_solution, { 2, 2 }, expected_batched:to_table({ flat = true }), tolerance)
    assert(exact_iterations == 0 and exact_residual <= (device == "cuda" and 1e-4 or 1e-10))
    local warm = sm.linalg.gmres(batched, batched_rhs, { x0 = tensor({ 0.1, 0.2, 0.3, 0.1 }, { 2, 2 }) })
    assert(table.concat(warm:shape(), "x") == "2x2")
    local batched_grad = sm.grad(function(b) return sm.linalg.gmres(batched, b):sum() end)(batched_rhs)
    local solve_grad = sm.grad(function(b) return sm.linalg.solve(batched, b):sum() end)(batched_rhs)
    check.tensor(batched_grad, { 2, 2 }, solve_grad:to_table({ flat = true }), device == "cuda" and 5e-4 or 2e-4)
    local higher = tensor({
        4, 0, 0, 2, 2, 0, 0, 3, 6, 0, 0, 4, 5, 0, 0, 8,
    }, { 2, 2, 2, 2 })
    local higher_solution, higher_iterations = sm.linalg.gmres(higher, sm.ones({ 2, 2, 2 }, { device = device }))
    assert(table.concat(higher_solution:shape(), "x") == "2x2x2"
        and higher_iterations >= 1 and higher_iterations <= 8)
    check.tensor(higher_solution, { 2, 2, 2 },
        { 1 / 4, 1 / 2, 1 / 2, 1 / 3, 1 / 6, 1 / 4, 1 / 5, 1 / 8 }, tolerance)
    check.fails("batch dimensions must match the matrix", function()
        sm.linalg.gmres(batched, tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }))
    end)
end

do
    local operator = function(x) return sm.matmul(matrix, x) end
    local free_solution, free_iterations, free_residual = sm.linalg.gmres(operator, rhs)
    check.tensor(free_solution, { 3 }, expected:to_table({ flat = true }), tolerance)
    assert(free_iterations >= 1 and free_iterations <= 12
        and free_residual <= 1e-6 * sm.linalg.vector_norm(rhs):get() + 1e-5)
    local matrix_rhs = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 })
    check.tensor(sm.linalg.gmres(operator, matrix_rhs), { 3, 2 },
        sm.linalg.solve(matrix, matrix_rhs):to_table({ flat = true }), tolerance)
    local warm = sm.linalg.gmres(operator, rhs, { x0 = expected })
    assert(select(2, sm.linalg.gmres(operator, rhs, { x0 = expected })) == 0)
    check.tensor(warm, { 3 }, expected:to_table({ flat = true }), tolerance)
    local preconditioned = sm.linalg.gmres(operator, rhs, { preconditioner = function(r) return r * 0.5 end })
    check.tensor(preconditioned, { 3 }, expected:to_table({ flat = true }), tolerance)
    local free_grad = sm.grad(function(b)
        return select(1, sm.linalg.gmres(operator, b)):sum()
    end)(rhs)
    local expected_grad = sm.grad(function(b)
        return select(1, sm.linalg.gmres(matrix, b)):sum()
    end)(rhs)
    check.tensor(free_grad, { 3 }, expected_grad:to_table({ flat = true }), 1e-4)
    check.fails("matrix-free solver requires a vector or 2D matrix right_hand_side", function()
        sm.linalg.gmres(operator, sm.ones({ 3, 2, 1 }))
    end)
    check.fails("matrix-free right_hand_side must be nonempty", function()
        sm.linalg.gmres(operator, sm.tensor({}, { 0 }))
    end)
    check.fails("jacobi preconditioner requires a tensor matrix", function()
        sm.linalg.gmres(operator, rhs, { preconditioner = "jacobi" })
    end)
    check.fails("matrix operator must return a tensor", function()
        sm.linalg.gmres(function() return 1 end, rhs)
    end)
    check.fails("matrix operator must return a tensor matching the input shape", function()
        sm.linalg.gmres(function() return sm.ones({ 4 }) end, rhs)
    end)
    check.fails("matrix operator must return a tensor sharing right-hand side dtype and device", function()
        sm.linalg.gmres(function(x) return x:cast("float64") end, rhs)
    end)
end

print("PASS " .. device .. " linalg.gmres nonsymmetric solves, restarts, iterations, residual, x0, preconditioners, matrix-free operators, gradients, float64, validation")
