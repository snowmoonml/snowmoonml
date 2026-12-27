-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local lapack = require("snowmoon.backend.cpu.lapack")
local enabled = os.getenv("SNOWMOON_OPENBLAS") ~= nil and os.getenv("SNOWMOON_OPENBLAS") ~= ""
if enabled then
    assert(lapack.available("float64") and lapack.available("float32"), "OpenBLAS LAPACK symbols did not load")
end
local function close(actual, expected, tolerance, label)
    assert((actual - expected):abs():max():get() <= tolerance, label)
end
for _, format in ipairs({ "float32", "float64" }) do
    local tolerance = format == "float32" and 2e-4 or 1e-9
    local matrix = sm.tensor({ 4, 1, 1, 3 }, { 2, 2 }, { dtype = format })
    local rhs = sm.tensor({ 1, 2 }, { 2 }, { dtype = format })
    local solution = sm.tensor({ 1 / 11, 7 / 11 }, { 2 }, { dtype = format })
    close(sm.linalg.solve(matrix, rhs), solution, tolerance, "solve " .. format)
    close(matrix:matmul(sm.linalg.solve(matrix, rhs)), rhs, tolerance, "solve residual " .. format)
    local inverse = sm.linalg.inv(matrix)
    close(matrix:matmul(inverse), sm.linalg.eye(2, { dtype = format }), tolerance, "inv " .. format)
    assert(math.abs(sm.linalg.det(matrix):get() - 11) <= tolerance)
    local sign, logabs = sm.linalg.slogdet(matrix)
    assert(math.abs(sign:get() - 1) <= tolerance and math.abs(logabs:get() - math.log(11)) <= tolerance)
    local lower = sm.linalg.cholesky(matrix)
    close(lower:matmul(lower:transpose(1, 2)), matrix, tolerance, "cholesky " .. format)
    local inverse_via_cholesky = sm.linalg.cholesky_inverse(lower)
    close(inverse_via_cholesky, inverse, tolerance, "cholesky_inverse " .. format)
    local upper_factor = sm.linalg.cholesky(matrix, { upper = true })
    local inverse_upper = sm.linalg.cholesky_inverse(upper_factor, { upper = true })
    close(inverse_upper, inverse, tolerance, "cholesky_inverse upper " .. format)
    close(matrix:matmul(sm.linalg.cholesky_solve(matrix, rhs)), rhs, tolerance, "cholesky_solve " .. format)
    local q, r = sm.linalg.qr(matrix)
    close(q:matmul(r), matrix, tolerance, "qr " .. format)
    local qc, rc = sm.linalg.qr(matrix, { mode = "complete" })
    close(qc:matmul(rc), matrix, tolerance, "qr complete " .. format)
    local triangular = sm.tensor({ 2, 1, 0, 3 }, { 2, 2 }, { dtype = format })
    local triangular_rhs = sm.tensor({ 1, 5 }, { 2 }, { dtype = format })
    local left_solution = sm.linalg.solve_triangular(triangular, triangular_rhs, { upper = true })
    close(triangular:matmul(left_solution), triangular_rhs, tolerance, "solve_triangular left " .. format)
    local matrix_rhs = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = format })
    local right_solution = sm.linalg.solve_triangular(triangular, matrix_rhs, { upper = true, left = false })
    close(right_solution:matmul(triangular), matrix_rhs, tolerance, "solve_triangular right " .. format)
    local transposed_rhs = sm.tensor({ 1, 2 }, { 2, 1 }, { dtype = format })
    local column_solution = sm.linalg.solve_triangular(triangular, transposed_rhs, { upper = true })
    close(triangular:matmul(column_solution), transposed_rhs, tolerance, "solve_triangular column " .. format)
    local unit_matrix = sm.tensor({ 1, 1, 0, 1 }, { 2, 2 }, { dtype = format })
    local unit_solution = sm.linalg.solve_triangular(unit_matrix, triangular_rhs,
        { upper = true, unitriangular = true })
    close(unit_matrix:matmul(unit_solution), triangular_rhs, tolerance, "solve_triangular unit " .. format)
    local dot_left = sm.tensor({ 1, 2, 3 }, { 3 }, { dtype = format })
    local dot_right = sm.tensor({ 4, -1, 2 }, { 3 }, { dtype = format })
    close(sm.linalg.dot(dot_left, dot_right), sm.tensor({ 8 }, {}, { dtype = format }), tolerance, "dot " .. format)
    close(sm.linalg.vector_norm(dot_left, { ord = 2 }),
        sm.tensor({ math.sqrt(14) }, {}, { dtype = format }), tolerance, "vector_norm " .. format)
    local dot_matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = format })
    local dot_other = sm.tensor({ 2, -1, 0, 5 }, { 2, 2 }, { dtype = format })
    close(sm.linalg.vecdot(dot_matrix, dot_other), sm.tensor({ 0, 20 }, { 2 }, { dtype = format }), tolerance, "vecdot " .. format)
    close(sm.linalg.vector_norm(dot_matrix, { axis = 2, ord = 2 }),
        sm.tensor({ math.sqrt(5), 5 }, { 2 }, { dtype = format }), tolerance, "vector_norm axis " .. format)
    close(sm.linalg.vector_norm(dot_matrix, { axis = 2, ord = 1 }),
        sm.tensor({ 3, 7 }, { 2 }, { dtype = format }), tolerance, "vector_norm ord1 " .. format)
    close(sm.linalg.vector_norm(dot_matrix, { ord = 1 }),
        sm.tensor({ 10 }, {}, { dtype = format }), tolerance, "vector_norm ord1 flat " .. format)
    local norm_matrix = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 }, { dtype = format })
    close(sm.linalg.matrix_norm(norm_matrix), sm.tensor({ math.sqrt(30), math.sqrt(174) }, { 2 }, { dtype = format }),
        tolerance, "matrix_norm fro " .. format)
    close(sm.linalg.matrix_norm(norm_matrix, { keepdim = true }),
        sm.tensor({ math.sqrt(30), math.sqrt(174) }, { 2, 1, 1 }, { dtype = format }), tolerance,
        "matrix_norm fro keepdim " .. format)
    local second_norm = norm_matrix:select(1, 2)
    local norm_one = sm.linalg.matrix_norm(second_norm, { ord = 1 })
    local norm_inf = sm.linalg.matrix_norm(second_norm, { ord = math.huge })
    check.tensor(norm_one, {}, { 14 }, tolerance)
    check.tensor(norm_inf, {}, { 15 }, tolerance)
    local nonfinite = sm.tensor({ 1, 2, 0 / 0, 4 }, { 2, 2 }, { dtype = format })
    for _, ord in ipairs({ "fro", 1, -1, math.huge, -math.huge }) do
        local result = sm.linalg.matrix_norm(nonfinite, { ord = ord }):get()
        assert(result ~= result, "matrix_norm must propagate a NaN for order " .. tostring(ord))
    end
    local p_lu, l_lu, u_lu = sm.linalg.lu(matrix)
    for _, right in ipairs({ triangular_rhs, matrix_rhs }) do
        local solved = sm.linalg.lu_solve(p_lu, l_lu, u_lu, right)
        close(matrix:matmul(solved), right, tolerance, "lu_solve " .. format .. " rhs rank " .. #right:shape())
        local transposed = sm.linalg.lu_solve(p_lu, l_lu, u_lu, right, { transpose = true })
        close(matrix:transpose(1, 2):matmul(transposed), right, tolerance,
            "lu_solve transpose " .. format .. " rhs rank " .. #right:shape())
    end

    local batch = sm.tensor({ 4, 1, 1, 3, 2, 0, 0, 5 }, { 2, 2, 2 }, { dtype = format })
    local rhs_batch = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = format })
    local batches = sm.linalg.solve(batch, rhs_batch)
    for index = 1, 2 do
        local single = sm.linalg.solve(batch:select(1, index), rhs_batch:select(1, index))
        close(batches:select(1, index), single, tolerance, "batched solve " .. format)
    end
    close(sm.linalg.inv(batch):matmul(batch), sm.ones({ 2, 2, 2 }, { dtype = format })
        * 0 + sm.linalg.eye(2, { dtype = format }):expand({ 2, 2, 2 }), tolerance, "batched inv " .. format)
    local dets = sm.linalg.det(batch)
    assert(math.abs(dets:get(1) - 11) <= tolerance and math.abs(dets:get(2) - 10) <= tolerance)
end
check.fails("singular", function()
    sm.linalg.solve(sm.tensor({ 1, 2, 2, 4 }, { 2, 2 }), sm.tensor({ 1, 2 }, { 2 }))
end)
check.fails("positive-definite", function()
    sm.linalg.cholesky(sm.tensor({ 1, 2, 2, 1 }, { 2, 2 }))
end)
check.fails("singular", function()
    sm.linalg.solve_triangular(sm.tensor({ 2, 1, 0, 0 }, { 2, 2 }), sm.tensor({ 1, 2 }, { 2 }), { upper = true })
end)
print("PASS " .. (enabled and "OpenBLAS LAPACK accelerated" or "fallback")
    .. " CPU solve/inv/det/slogdet/cholesky/cholesky-inverse/QR/triangular/LU-solve/BLAS-level1 parity")
