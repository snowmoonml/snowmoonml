-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.linalg")
local higher_rank_fixture = require("tests.fixtures.linalg_higher_rank")

local device = arg[1] or "cpu"
local linalg = sm.linalg

local function from_fixture(name, dtype)
    local entry = fixture[name]
    return sm.tensor(entry.values, entry.shape, { device = device, dtype = dtype or "float64" })
end

local function expect(name, actual, dtype, tolerance)
    local entry = fixture[name]
    check.tensor(actual, entry.shape, entry.values, tolerance or ((dtype or "float64") == "float64" and 1e-9 or 2e-5))
end

-- eye, trace, outer, dot, and diag
local eye = linalg.eye(2, 3, { device = device })
expect("eye23", eye, "float32", 0)
assert(eye:dtype() == "float32" and eye:device() == device)
assert(linalg.eye(3, { device = device }):get(2, 2) == 1 and linalg.eye(3, { device = device }):get(2, 3) == 0)
assert(linalg.eye(2, { dtype = "float64", device = device }):dtype() == "float64")
assert(linalg.eye(0, 3, { device = device }):shape()[1] == 0 and linalg.eye(0, 3, { device = device }):shape()[2] == 3)
check.fails("eye rows must be an integer >= 0", function() linalg.eye(-1) end)
check.fails("eye supports float32 and float64", function() linalg.eye(2, { dtype = "int32" }) end)
check.fails("unknown eye option", function() linalg.eye(2, { requires_grad = true }) end)

expect("trace_spd3", linalg.trace(from_fixture("spd3")))
local batch_trace = linalg.trace(from_fixture("batch_spd"))
check.tensor(batch_trace, { 2 }, { 7, 14 }, 1e-9)
check.gradient(function(value) return linalg.trace(value) end, { from_fixture("spd3", "float32") })
local trace_jit = sm.jit(linalg.trace)
assert((trace_jit(from_fixture("spd3")) - linalg.trace(from_fixture("spd3"))):abs():max():get() < 1e-12)

expect("outer_vals", linalg.outer(
    sm.tensor({ 1, 2 }, nil, { device = device, dtype = "float64" }),
    sm.tensor({ 3, 4, 5 }, nil, { device = device, dtype = "float64" })))
expect("dot_vals", linalg.dot(
    sm.tensor({ 1, 2, 3 }, nil, { device = device, dtype = "float64" }),
    sm.tensor({ 4, 5, 6 }, nil, { device = device, dtype = "float64" })))
check.gradient(function(a, b) return linalg.outer(a, b) end, {
    sm.tensor({ 1, 2 }, nil, { device = device }), sm.tensor({ 3, 4 }, nil, { device = device }),
})
check.gradient(function(a, b) return linalg.dot(a, b) end, {
    sm.tensor({ 1, 2, 3 }, nil, { device = device }), sm.tensor({ 4, 5, 6 }, nil, { device = device }),
})
check.fails("outer expects two 1D tensors", function() linalg.outer(from_fixture("spd2"), from_fixture("b2")) end)
check.fails("dot expects two 1D tensors", function() linalg.dot(from_fixture("spd2"), from_fixture("b2")) end)
check.fails("matching lengths", function()
    linalg.dot(sm.tensor({ 1, 2 }), sm.tensor({ 1, 2, 3 }))
end)
check.fails("at least two dimensions", function() linalg.trace(sm.tensor({ 1, 2 })) end)
check.fails("equal trailing matrix dimensions", function() linalg.trace(sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })) end)

local m23 = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device, dtype = "float64" })
expect("diag_m23_0", linalg.diag(m23))
expect("diag_m23_1", linalg.diag(m23, 1))
expect("diag_m23_neg1", linalg.diag(m23, -1))
assert(linalg.diag(m23, 5):shape()[1] == 0)
assert(linalg.diag(m23, -5):shape()[1] == 0)
check.gradient(function(value) return linalg.diag(value) end, { from_fixture("spd3", "float32") })
check.gradient(function(value) return linalg.diag(value, 1) end, { from_fixture("spd3", "float32") })
local diag_jit = sm.jit(function(value) return linalg.diag(value, -1) end)
assert((diag_jit(m23) - linalg.diag(m23, -1)):abs():max():get() == 0)

local vector = sm.tensor({ 1, 2 }, nil, { device = device, dtype = "float64" })
expect("diag_vec", linalg.diag(vector))
expect("diag_vec_1", linalg.diag(vector, 1))
expect("diag_vec_neg1", linalg.diag(vector, -1))
local vector32 = vector:cast("float32")
check.gradient(function(value) return linalg.diag(value) end, { vector32:clone() })
check.gradient(function(value) return linalg.diag(value, 1) end, { vector32:clone() })
check.gradient(function(value) return linalg.diag(value, -1) end, { vector32:clone() })
check.fails("diag offset must be an exact integer", function() linalg.diag(vector, 0.5) end)
check.fails("1D or 2D tensor", function() linalg.diag(from_fixture("batch_spd")) end)
check.fails("supports float32 and float64", function() linalg.diag(sm.indices({ 1, 2 })) end)
local diag_vector_jit = sm.jit(function(value) return linalg.diag(value) end)
local diag_vector_expected = linalg.diag(vector)
check.tensor(diag_vector_jit(vector), diag_vector_expected:shape(), diag_vector_expected:to_table({ flat = true }), 0)

local ao = sm.tensor({ 1, 2 }, nil, { device = device })
local bo = sm.tensor({ 3, 4 }, nil, { device = device })
local outer_jit = sm.jit(linalg.outer)
assert((outer_jit(ao, bo) - linalg.outer(ao, bo)):abs():max():get() == 0)
local dot_jit = sm.jit(linalg.dot)
assert((dot_jit(ao, bo) - linalg.dot(ao, bo)):abs():max():get() == 0)
local eye_jit = sm.jit(function() return linalg.eye(2, { device = device }) end)
check.fails("unavailable inside sm.jit", function() eye_jit() end)

-- cholesky
local spd2, spd3 = from_fixture("spd2"), from_fixture("spd3")
local batch_spd = from_fixture("batch_spd")
expect("chol2", linalg.cholesky(spd2))
expect("chol3", linalg.cholesky(spd3))
expect("chol_batch", linalg.cholesky(batch_spd))
local function close_chol(actual, expected, label, tolerance)
    local diff = (actual - expected):abs():max():get()
    assert(diff <= (tolerance or 1e-9), label .. " differs: " .. tostring(diff))
end
local chol2 = linalg.cholesky(spd2)
close_chol(chol2:matmul(chol2:transpose(1, 2)), spd2, "cholesky reconstruction")
local chol3_32 = linalg.cholesky(from_fixture("spd3", "float32"))
assert(chol3_32:dtype() == "float32")
local chol_jit = sm.jit(linalg.cholesky)
close_chol(chol_jit(from_fixture("spd3", "float32")), linalg.cholesky(from_fixture("spd3", "float32")), "cholesky JIT")
check.fails("positive-definite", function() linalg.cholesky(from_fixture("swap")) end)
check.fails("square matrix on the trailing two dimensions", function() linalg.cholesky(m23) end)
check.fails("supports float32 and float64", function() linalg.cholesky(sm.indices({ 1, 2 })) end)
local spd3_grad = spd3:clone():requires_grad_()
local weight_chol = from_fixture("w3chol")
local chol_loss = (linalg.cholesky(spd3_grad) * weight_chol):sum()
chol_loss:backward()
-- Cholesky reads the lower triangle only. Torch's symmetric backward splits
-- off-diagonal derivatives across both triangles; our coordinate gradient is
-- twice the torch lower-triangle entry and zero in the unused upper triangle.
local torch_chol_grad = fixture.grad_chol3
for row = 1, 3 do
    for column = 1, 3 do
        local expected_grad
        if row == column then
            expected_grad = torch_chol_grad.values[(row - 1) * 3 + column]
        elseif row > column then
            expected_grad = 2 * torch_chol_grad.values[(row - 1) * 3 + column]
        else
            expected_grad = 0
        end
        assert(math.abs(spd3_grad.grad:get(row, column) - expected_grad) < 1e-8,
            ("cholesky gradient mismatch at (%d, %d)"):format(row, column))
    end
end
check.gradient(function(value) return linalg.cholesky(value) end, { from_fixture("spd3", "float32") })

-- solve and inv
expect("solve2_vec", linalg.solve(spd2, from_fixture("b2")))
expect("solve2_mat", linalg.solve(spd2, from_fixture("b2mat")))
expect("solve3_vec", linalg.solve(spd3, from_fixture("b3")))
expect("solve3_mat", linalg.solve(spd3, from_fixture("b3mat")))
expect("solve_swap", linalg.solve(from_fixture("swap"), from_fixture("b2")))
expect("solve_rand3", linalg.solve(from_fixture("rand3"), from_fixture("b3")))
expect("inv2", linalg.inv(spd2))
expect("inv3", linalg.inv(spd3))
close_chol(spd3:matmul(linalg.solve(spd3, from_fixture("b3mat"))), from_fixture("b3mat"), "solve residual")
close_chol(linalg.inv(spd3):matmul(spd3), linalg.eye(3, { dtype = "float64", device = device }), "inverse product")

local solve32 = linalg.solve(from_fixture("spd3", "float32"), from_fixture("b3mat", "float32"))
assert(solve32:dtype() == "float32" and solve32:shape()[1] == 3 and solve32:shape()[2] == 2)
local inv32 = linalg.inv(from_fixture("spd2", "float32"))
assert(inv32:dtype() == "float32")

local solve_A = spd3:clone():requires_grad_()
local solve_B = from_fixture("b3mat"):requires_grad_()
local weight_solve = from_fixture("w3mat")
local solve_loss = (linalg.solve(solve_A, solve_B) * weight_solve):sum()
solve_loss:backward()
expect("grad_solve3_A", solve_A.grad, "float64", 1e-8)
expect("grad_solve3_B", solve_B.grad, "float64", 1e-8)

local swap_A = from_fixture("swap"):requires_grad_()
local swap_B = from_fixture("b2"):requires_grad_()
local swap_loss = (linalg.solve(swap_A, swap_B) * from_fixture("w2vec")):sum()
swap_loss:backward()
expect("grad_solve_swap_A", swap_A.grad, "float64", 1e-8)
expect("grad_solve_swap_B", swap_B.grad, "float64", 1e-8)

local inv_A = spd3:clone():requires_grad_()
local inv_loss = (linalg.inv(inv_A) * weight_chol):sum()
inv_loss:backward()
expect("grad_inv3", inv_A.grad, "float64", 1e-8)

-- det
expect("det2", linalg.det(spd2))
expect("det3", linalg.det(spd3))
expect("det_swap", linalg.det(from_fixture("swap")))
expect("det_rand3", linalg.det(from_fixture("rand3")))
assert(#linalg.det(spd3):shape() == 0)
assert(linalg.det(sm.tensor({ 1, 2, 2, 4 }, { 2, 2 })):get() == 0)
local det_swap_A = from_fixture("swap"):requires_grad_()
linalg.det(det_swap_A):backward()
expect("grad_det_swap", det_swap_A.grad, "float64", 1e-8)
local det_rand_A = from_fixture("rand3"):requires_grad_()
linalg.det(det_rand_A):backward()
expect("grad_det_rand3", det_rand_A.grad, "float64", 1e-8)

check.fails("matrix is singular", function() linalg.solve(sm.tensor({ 1, 2, 2, 4 }, { 2, 2 }), sm.tensor({ 1, 2 })) end)
check.fails("matrix is singular", function() linalg.inv(sm.tensor({ 1, 2, 2, 4 }, { 2, 2 })) end)
check.fails("square matrix on the trailing two dimensions", function() linalg.solve(m23, from_fixture("b2")) end)
check.fails("square matrix on the trailing two dimensions", function() linalg.inv(m23) end)
check.fails("square matrix on the trailing two dimensions", function() linalg.det(m23) end)
check.fails("right-hand side matrix dimension must match", function() linalg.solve(spd2, from_fixture("b3")) end)
-- Batched solves, inverses, and determinants use the leading batch dimensions.
local batch_A = from_fixture("batch_spd")
expect("solve_batch_vec", linalg.solve(batch_A, from_fixture("batch_b_vec")))
expect("solve_batch_mat", linalg.solve(batch_A, from_fixture("batch_b_mat")))
expect("inv_batch", linalg.inv(batch_A))
local batch_det = linalg.det(batch_A)
expect("det_batch", batch_det)
check.gradient(function(value, rhs) return linalg.solve(value, rhs) end, {
    from_fixture("batch_spd", "float32"), from_fixture("batch_b_vec", "float32"),
})
check.gradient(function(value) return linalg.inv(value) end, { from_fixture("batch_spd", "float32") })
check.gradient(function(value) return linalg.det(value) end, { from_fixture("batch_spd", "float32") })
local shared_vector = from_fixture("b2")
local batch_shared_vector = linalg.solve(batch_A, shared_vector)
assert(batch_shared_vector:shape()[1] == 2 and batch_shared_vector:shape()[2] == 2)
check.tensor(batch_shared_vector:select(1, 1), { 2 },
    linalg.solve(batch_A:select(1, 1), shared_vector):to_table({ flat = true }), 1e-10)
check.tensor(batch_shared_vector:select(1, 2), { 2 },
    linalg.solve(batch_A:select(1, 2), shared_vector):to_table({ flat = true }), 1e-10)
local broadcast_vector = linalg.solve(batch_A, sm.tensor({ 1, 2 }, { 1, 2 }, { device = device, dtype = "float64" }))
check.tensor(broadcast_vector, { 2, 2 }, batch_shared_vector:to_table({ flat = true }), 1e-10)
local shared_matrix = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device, dtype = "float64" })
local batch_shared_matrix = linalg.solve(batch_A, shared_matrix)
assert(table.concat(batch_shared_matrix:shape(), "x") == "2x2x3")
for row = 1, 2 do
    check.tensor(batch_shared_matrix:select(1, row), { 2, 3 },
        linalg.solve(batch_A:select(1, row), shared_matrix):to_table({ flat = true }), 1e-10)
end
local solve_broadcast_grad = sm.grad(function(rhs)
    return linalg.solve(batch_A, rhs):sum()
end)(shared_vector)
assert(solve_broadcast_grad:shape()[1] == 2 and solve_broadcast_grad:cast("float32"):isfinite():all():get())
check.fails("right-hand side batch dimensions must match", function()
    linalg.solve(batch_A, sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 },
        { device = device, dtype = "float64" }))
end)
check.fails("right-hand side must be a vector or matrix", function()
    linalg.solve(spd2, sm.tensor({ 1, 2, 3, 4 }, { 1, 1, 4 }, { device = device, dtype = "float64" }))
end)
check.fails("share a device and dtype", function()
    linalg.solve(spd2, from_fixture("b2", "float32"))
end)
local solve_jit = sm.jit(linalg.solve)
close_chol(solve_jit(spd2, from_fixture("b2")), from_fixture("solve2_vec"), "solve JIT vector")
close_chol(solve_jit(batch_A, from_fixture("batch_b_mat")), from_fixture("solve_batch_mat"), "solve JIT batch")
local inv_jit = sm.jit(linalg.inv)
close_chol(inv_jit(spd2), from_fixture("inv2"), "inv JIT")
close_chol(inv_jit(batch_A), from_fixture("inv_batch"), "inv JIT batch")
local det_jit = sm.jit(linalg.det)
expect("det2", det_jit(spd2))
expect("det_batch", det_jit(batch_A))

-- Rank-4 batched Cholesky, solve, inverse, determinant.
do
    local function higher(name)
        local entry = higher_rank_fixture[name]
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = "float64" })
    end
    local spd = higher("spd_rank4")
    local chol = linalg.cholesky(spd)
    check.tensor(chol, higher_rank_fixture.spd_rank4_cholesky.shape,
        higher_rank_fixture.spd_rank4_cholesky.values, 1e-9)
    local rhs = higher("rhs_rank4")
    local solution = linalg.solve(spd, rhs)
    check.tensor(solution, higher_rank_fixture.solve_rank4.shape,
        higher_rank_fixture.solve_rank4.values, 1e-8)
    local inverse = linalg.inv(spd)
    check.tensor(inverse, higher_rank_fixture.inv_rank4.shape,
        higher_rank_fixture.inv_rank4.values, 1e-8)
    local determinant = linalg.det(spd)
    check.tensor(determinant, higher_rank_fixture.det_rank4.shape,
        higher_rank_fixture.det_rank4.values, 1e-8)
    local compiled_solve = sm.jit(linalg.solve)
    check.tensor(compiled_solve(spd, rhs), higher_rank_fixture.solve_rank4.shape,
        higher_rank_fixture.solve_rank4.values, 1e-8)
end

do
    local symmetric = from_fixture("spd2", "float64")
    local noncontiguous = symmetric:transpose(1, 2)
    expect("solve2_vec", linalg.solve(noncontiguous, from_fixture("b2")))
    expect("inv2", linalg.inv(noncontiguous))
    expect("det2", linalg.det(noncontiguous))
    local tracked = from_fixture("spd2", "float64"):requires_grad_()
    local detached_det = sm.no_grad(linalg.det, tracked)
    assert(not detached_det:requires_grad())
    expect("det2", detached_det)
    expect("chol2", linalg.cholesky(noncontiguous))
    local detached_chol = sm.no_grad(linalg.cholesky, tracked)
    assert(not detached_chol:requires_grad())
    expect("chol2", detached_chol)
end
print("PASS " .. device .. " einsum-powered linalg: eye, trace, diag, outer, dot, cholesky, solve, inv, det, gradients, JIT, and validation")
