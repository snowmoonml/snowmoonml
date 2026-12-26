-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.decompositions")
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

local function max_difference(left, right)
    return (left - right):abs():max():get()
end

local function assert_close(actual, expected, label, tolerance)
    local difference = max_difference(actual, expected)
    assert(difference <= (tolerance or 1e-9), ("%s differs: %.12g"):format(label, difference))
end

local function identity(shape, dtype)
    local n = shape[#shape]
    local batch_shape = {}
    for index = 1, #shape - 1 do batch_shape[index] = shape[index] end
    local matrix = linalg.eye(n, { device = device, dtype = dtype or "float64" })
    if #batch_shape > 0 then return matrix:expand(shape) end
    return matrix
end

local function diagonal_batch(values)
    local shape = values:shape()
    local rank = #shape
    local n = shape[rank]
    local output_shape = {}
    for index = 1, rank - 1 do output_shape[index] = shape[index] end
    output_shape[rank] = n
    output_shape[rank + 1] = n
    local result = sm.zeros(output_shape, { device = device, dtype = values:dtype() })
    sm.no_grad(function()
        if rank == 1 then
            for index = 1, n do result:set_(values:get(index), index, index) end
        else
            for batch = 1, shape[1] do
                for index = 1, n do result:set_(values:get(batch, index), batch, index, index) end
            end
        end
    end)
    return result
end

-- Symmetric eigendecomposition
for _, name in ipairs({ "eigh2", "eigh3", "eigh_batch", "eigh_diag" }) do
    local matrix = from_fixture(name)
    local values, vectors = linalg.eigh(matrix)
    expect(name .. "_values", values)
    local rank = #matrix:shape()
    local n = matrix:shape()[rank]
    assert(vectors:shape()[rank - 1] == n and vectors:shape()[rank] == n)
    local diagonal = diagonal_batch(values)
    local reconstruction = vectors:matmul(diagonal):matmul(vectors:transpose(rank - 1, rank))
    assert_close(reconstruction, matrix, name .. " reconstruction")
    local orthogonal = vectors:transpose(rank - 1, rank):matmul(vectors)
    local batch_shape = {}
    for index = 1, rank - 1 do batch_shape[index] = matrix:shape()[index] end
    batch_shape[rank] = n
    batch_shape[rank + 1] = n
    assert_close(orthogonal, identity(batch_shape), name .. " orthogonality")
    if name == "eigh_diag" then
        check.tensor(values, { 3 }, { 1, 2, 3 })
        check.tensor(vectors, { 3, 3 }, { 0, 0, 1, 1, 0, 0, 0, 1, 0 })
    end
end

check.gradient(function(value)
    local values = linalg.eigh(value)
    return values
end, { from_fixture("eigh2", "float32") })
check.gradient(function(value)
    local values, vectors = linalg.eigh(value)
    return (vectors * sm.tensor({ 0.3, -0.2, 0.5, 0.7 }, { 2, 2 }, { device = device })):sum()
end, { from_fixture("eigh2", "float32") })
local eigh_compiled = sm.jit(linalg.eigh)
local eigh32 = from_fixture("eigh2", "float32")
local eager_values, eager_vectors = linalg.eigh(eigh32)
local compiled_values, compiled_vectors = eigh_compiled(eigh32)
assert_close(compiled_values, eager_values, "eigh JIT values", 1e-6)
assert_close(compiled_vectors:abs(), eager_vectors:abs(), "eigh JIT vectors", 1e-6)
check.fails("square matrix on the trailing two dimensions", function()
    linalg.eigh(from_fixture("svd32"))
end)
do
    local symmetric = from_fixture("eigh2", "float64")
    local noncontiguous = symmetric:transpose(1, 2)
    assert(noncontiguous:strides()[1] == 1 and noncontiguous:strides()[2] == 2)
    local values, vectors = linalg.eigh(noncontiguous)
    expect("eigh2_values", values)
    assert_close(vectors:matmul(diagonal_batch(values)):matmul(vectors:transpose(1, 2)),
        noncontiguous, "non-contiguous eigh reconstruction")
    local tracked = from_fixture("eigh2", "float64"):requires_grad_()
    local detached_values, detached_vectors = sm.no_grad(linalg.eigh, tracked)
    assert(not detached_values:requires_grad() and not detached_vectors:requires_grad())
    expect("eigh2_values", detached_values)
end
check.fails("sweeps must be a positive exact integer", function()
    linalg.eigh(eigh32, { sweeps = 0 })
end)
check.fails("unknown linalg.eigh option", function()
    linalg.eigh(eigh32, { pivot = true })
end)
do
    local raw = sm.tensor({ 2, 9, 0, 3 }, { 2, 2 }, { dtype = "float64" })
    check.tensor(linalg.eigh(raw, { uplo = "L" }), { 2 }, { 2, 3 }, 1e-10)
    local upper_values = linalg.eigh(raw, { uplo = "U" })
    check.tensor(upper_values, { 2 }, { -6.513878188659973, 11.513878188659973 }, 1e-9)
    check.tensor(linalg.eigvalsh(raw, { uplo = "L" }), { 2 }, { 2, 3 }, 1e-10)
    local raw3 = sm.tensor({ 4, 99, 98, 1, 5, 97, 2, 3, 6 }, { 3, 3 }, { dtype = "float64" })
    check.tensor(linalg.eigvalsh(raw3, { uplo = "L" }), { 3 },
        { 2.194397166623187, 3.386770160637202, 9.41883267273961 }, 1e-7)
    check.tensor(linalg.eigvalsh(raw3, { uplo = "U" }), { 3 },
        { -94.73205080756888, -91.26794919243112, 201 }, 1e-7)
    check.fails("uplo must be 'L' or 'U'", function() linalg.eigh(raw, { uplo = "X" }) end)
end
if device == "cpu" then
    local n = 16
    local data = {}
    for row = 1, n do
        for column = 1, n do
            local value = ((row * 31 + column * 17) % 23 - 11) / 7
            data[(row - 1) * n + column] = value
        end
    end
    for row = 1, n do
        for column = row + 1, n do
            local average = (data[(row - 1) * n + column] + data[(column - 1) * n + row]) / 2
            data[(row - 1) * n + column], data[(column - 1) * n + row] = average, average
        end
    end
    local large = sm.tensor(data, { n, n }, { device = "cpu", dtype = "float32" })
    local large_values, large_vectors = linalg.eigh(large)
    assert_close(large_vectors:matmul(sm.linalg.diag(large_values)):matmul(large_vectors:transpose(1, 2)),
        large, "large CPU eigh reconstruction", 5e-5)
    assert_close(large_vectors:transpose(1, 2):matmul(large_vectors),
        identity({ n, n }, "float32"), "large CPU eigh orthogonality", 5e-5)
    local sorted_values = large_values:to_table({ flat = true })
    for index = 2, n do assert(sorted_values[index] >= sorted_values[index - 1]) end
    local function lcg(m, shape)
        local values, seed = {}, 29
        for index = 1, m * shape[2] do
            seed = (seed * 1103515245 + 12345) % 2147483648
            values[index] = (seed / 2147483648 - 0.5) * 2
        end
        return sm.tensor(values, { m, shape[2] }, { device = "cpu", dtype = "float64" })
    end
    for _, shape in ipairs({ { 16, 12 }, { 12, 16 } }) do
        local matrix = lcg(shape[1], { shape[1], shape[2] })
        local left, singular, right = linalg.svd(matrix)
        local k = math.min(shape[1], shape[2])
        assert_close(left:matmul(sm.linalg.diag(singular)):matmul(right), matrix,
            "large CPU svd reconstruction " .. shape[1] .. "x" .. shape[2], 1e-9)
        assert_close(left:transpose(1, 2):matmul(left), identity({ k, k }, "float64"),
            "large CPU svd left orthogonality " .. shape[1] .. "x" .. shape[2], 1e-9)
        assert_close(right:matmul(right:transpose(1, 2)), identity({ k, k }, "float64"),
            "large CPU svd right orthogonality " .. shape[1] .. "x" .. shape[2], 1e-9)
    end
    local rank_data = {}
    for row = 1, n do
        for column = 1, n do rank_data[(row - 1) * n + column] = row * column end
    end
    local rank_one = sm.tensor(rank_data, { n, n }, { device = "cpu", dtype = "float64" })
    local left_one, singular_one, right_one = linalg.svd(rank_one)
    assert_close(left_one:matmul(sm.linalg.diag(singular_one)):matmul(right_one), rank_one,
        "large rank-deficient CPU svd reconstruction", 1e-9)
    assert_close(left_one:transpose(1, 2):matmul(left_one), identity({ n, n }, "float64"),
        "large rank-deficient CPU svd orthogonality", 1e-9)
end
check.fails("batch dimensions must be positive", function()
    linalg.eigh(sm.zeros({ 0, 2, 2 }, { device = device }))
end)

-- Singular value decomposition
for _, name in ipairs({ "svd32", "svd23", "svd33", "svd_batch" }) do
    local matrix = from_fixture(name)
    local left, singular, right = linalg.svd(matrix)
    expect(name .. "_values", singular)
    local rank = #matrix:shape()
    local rows, columns = matrix:shape()[rank - 1], matrix:shape()[rank]
    local k = math.min(rows, columns)
    assert(left:shape()[rank - 1] == rows and left:shape()[rank] == k)
    assert(singular:shape()[rank - 1] == k)
    assert(right:shape()[rank - 1] == k and right:shape()[rank] == columns)
    local diagonal = diagonal_batch(singular)
    local reconstruction = left:matmul(diagonal):matmul(right)
    assert_close(reconstruction, matrix, name .. " reconstruction")
    local batch_shape = {}
    for index = 1, rank - 2 do batch_shape[index] = matrix:shape()[index] end
    batch_shape[#batch_shape + 1] = k
    batch_shape[#batch_shape + 1] = k
    assert_close(left:transpose(rank - 1, rank):matmul(left), identity(batch_shape), name .. " left orthogonality")
    assert_close(right:matmul(right:transpose(rank - 1, rank)), identity(batch_shape), name .. " right orthogonality")
end
for _, name in ipairs({ "svd32", "svd23", "svd33", "svd_batch" }) do
    local matrix = from_fixture(name)
    local left, singular, right = linalg.svd(matrix, { full_matrices = true })
    expect(name .. "_values", singular)
    local rank = #matrix:shape()
    local rows, columns = matrix:shape()[rank - 1], matrix:shape()[rank]
    local k = math.min(rows, columns)
    assert(left:shape()[rank - 1] == rows and left:shape()[rank] == rows, name .. " full left shape")
    assert(right:shape()[rank - 1] == columns and right:shape()[rank] == columns, name .. " full right shape")
    local left_reduced = left:slice(rank, 1, k)
    local right_reduced = right:slice(rank - 1, 1, k)
    local reconstruction = left_reduced:matmul(diagonal_batch(singular)):matmul(right_reduced)
    assert_close(reconstruction, matrix, name .. " full reconstruction")
    local prefix = {}
    for index = 1, rank - 2 do prefix[index] = matrix:shape()[index] end
    local left_shape, right_shape = {}, {}
    for index = 1, #prefix do left_shape[index], right_shape[index] = prefix[index], prefix[index] end
    left_shape[#left_shape + 1], left_shape[#left_shape + 2] = rows, rows
    right_shape[#right_shape + 1], right_shape[#right_shape + 2] = columns, columns
    assert_close(left:transpose(rank - 1, rank):matmul(left), identity(left_shape), name .. " full left orthogonality")
    assert_close(right:matmul(right:transpose(rank - 1, rank)), identity(right_shape), name .. " full right orthogonality")
end
check.fails("full_matrices must be a boolean", function()
    linalg.svd(from_fixture("svd23"), { full_matrices = 1 })
end)
local zero_matrix = sm.zeros({ 3, 2 }, { device = device, dtype = "float64" })
local zero_left, zero_singular, zero_right = linalg.svd(zero_matrix)
check.tensor(zero_singular, { 2 }, { 0, 0 })
assert_close(zero_left:transpose(1, 2):matmul(zero_left), linalg.eye(2, { device = device, dtype = "float64" }),
    "zero SVD left orthogonality")
assert_close(zero_right:matmul(zero_right:transpose(1, 2)), linalg.eye(2, { device = device, dtype = "float64" }),
    "zero SVD right orthogonality")
local rank_one = sm.tensor({ 1, 2, 2, 4, 3, 6 }, { 3, 2 }, { device = device, dtype = "float64" })
local rank_left, rank_singular, rank_right = linalg.svd(rank_one)
assert_close(rank_left:matmul(diagonal_batch(rank_singular)):matmul(rank_right), rank_one, "rank-one SVD")
assert(math.abs(rank_singular:get(2)) < 1e-9)
assert_close(rank_left:transpose(1, 2):matmul(rank_left), linalg.eye(2, { device = device, dtype = "float64" }),
    "rank-one SVD orthogonality")

check.gradient(function(value)
    local _, singular = linalg.svd(value)
    return singular
end, { from_fixture("svd32", "float32"):slice(1, 1, 2):reshape({ 2, 2 }) })
local svd_square = from_fixture("svd2x2", "float32")
check.gradient(function(value)
    local left, singular, right = linalg.svd(value)
    return (singular * sm.tensor({ 0.5, -0.25 }, { 2 }, { device = device })):sum()
end, { svd_square })
local svd_compiled = sm.jit(linalg.svd)
local svd_input = from_fixture("svd23", "float32")
local eager_left, eager_singular, eager_right = linalg.svd(svd_input)
local compiled_left, compiled_singular, compiled_right = svd_compiled(svd_input)
assert_close(compiled_singular, eager_singular, "svd JIT singular values", 1e-5)
assert_close(compiled_left:matmul(diagonal_batch(compiled_singular)):matmul(compiled_right), svd_input,
    "svd JIT reconstruction", 1e-5)
check.fails("matrix with at least two dimensions", function() linalg.svd(sm.tensor({ 1, 2 })) end)
check.fails("sweeps must be a positive exact integer", function() linalg.svd(svd_input, { sweeps = 0 }) end)
check.fails("unknown linalg.svd option", function() linalg.svd(svd_input, { mode = "full" }) end)
check.fails("batch dimensions must be positive", function()
    linalg.svd(sm.zeros({ 0, 2, 3 }, { device = device }))
end)
do
    local storage = from_fixture("svd23", "float64")
    local noncontiguous = storage:transpose(1, 2)
    assert(noncontiguous:strides()[1] == 1)
    local left, values, right = linalg.svd(noncontiguous)
    expect("svd23_values", values)
    assert_close(left:matmul(diagonal_batch(values)):matmul(right), noncontiguous,
        "non-contiguous SVD reconstruction")
    local tracked = from_fixture("svd32", "float64"):requires_grad_()
    local detached_left, detached_values, detached_right = sm.no_grad(linalg.svd, tracked)
    assert(not detached_left:requires_grad() and not detached_values:requires_grad()
        and not detached_right:requires_grad())
    expect("svd32_values", detached_values)
end

-- QR decomposition
for _, name in ipairs({ "qr32", "qr23", "qr_batch" }) do
    local matrix = from_fixture(name)
    local orthogonal, upper = linalg.qr(matrix)
    local rank = #matrix:shape()
    local rows, columns = matrix:shape()[rank - 1], matrix:shape()[rank]
    local k = math.min(rows, columns)
    assert(orthogonal:shape()[rank - 1] == rows and orthogonal:shape()[rank] == k)
    assert(upper:shape()[rank - 1] == k and upper:shape()[rank] == columns)
    assert_close(orthogonal:matmul(upper), matrix, name .. " reconstruction")
    local batch_shape = {}
    for index = 1, rank - 2 do batch_shape[index] = matrix:shape()[index] end
    batch_shape[#batch_shape + 1] = k
    batch_shape[#batch_shape + 1] = k
    assert_close(orthogonal:transpose(rank - 1, rank):matmul(orthogonal), identity(batch_shape),
        name .. " orthogonality")
    local batches = rank == 2 and 1 or matrix:shape()[1]
    for batch = 1, batches do
        for row = 1, k do
            for column = 1, columns do
                if row > column then
                    local value = rank == 2 and upper:get(row, column) or upper:get(batch, row, column)
                    assert(math.abs(value) == 0, "QR R must be upper triangular")
                end
            end
        end
    end
    local complete_orthogonal, complete_upper = linalg.qr(matrix, { mode = "complete" })
    assert(complete_orthogonal:shape()[rank - 1] == rows and complete_orthogonal:shape()[rank] == rows)
    assert(complete_upper:shape()[rank - 1] == rows and complete_upper:shape()[rank] == columns)
    assert_close(complete_orthogonal:matmul(complete_upper), matrix, name .. " complete reconstruction")
end
check.gradient(function(value)
    local orthogonal, upper = linalg.qr(value)
    return orthogonal * sm.tensor({ 0.3, -0.2, 0.5, 0.7 }, { 2, 2 }, { device = device })
end, { from_fixture("qr32", "float32"):slice(1, 1, 2):reshape({ 2, 2 }) })
check.gradient(function(value)
    local orthogonal, upper = linalg.qr(value)
    return upper * sm.tensor({ 0.3, -0.2, 0.5, 0.7 }, { 2, 2 }, { device = device })
end, { from_fixture("qr32", "float32"):slice(1, 1, 2):reshape({ 2, 2 }) })
local qr_compiled = sm.jit(linalg.qr)
local qr_input = from_fixture("qr32", "float32")
local qr_q, qr_r = linalg.qr(qr_input)
local jit_q, jit_r = qr_compiled(qr_input)
assert_close(jit_r:abs(), qr_r:abs(), "qr JIT upper", 1e-5)
assert_close(jit_q:matmul(jit_r), qr_input, "qr JIT reconstruction", 1e-5)
check.fails("matrix with at least two dimensions", function() linalg.qr(sm.tensor({ 1, 2 })) end)
local empty_qr, r_only = linalg.qr(qr_input, { mode = "r" })
assert(#empty_qr:shape() == 1 and empty_qr:shape()[1] == 0)
assert(empty_qr:dtype() == qr_input:dtype() and empty_qr:device() == qr_input:device())
assert_close(r_only, qr_r, "qr mode r upper")
local qr_compiled_r = sm.jit(function(value) return linalg.qr(value, { mode = "r" }) end)
local jit_empty_qr, jit_r_only = qr_compiled_r(qr_input)
assert(#jit_empty_qr:shape() == 1 and jit_empty_qr:shape()[1] == 0 and jit_empty_qr:dtype() == qr_input:dtype())
assert_close(jit_r_only, r_only, "qr mode r JIT upper", 1e-5)
local qr_grad = sm.grad(function(value)
    local _, upper = linalg.qr(value, { mode = "r" })
    return upper:sum()
end)(from_fixture("qr32", "float32"))
assert(qr_grad:shape()[1] == 3 and qr_grad:shape()[2] == 2 and qr_grad:cast("float32"):isfinite():all():get())
check.fails("mode must be 'reduced', 'complete', or 'r'", function()
    linalg.qr(qr_input, { mode = "bogus" })
end)
check.fails("unknown linalg.qr option", function() linalg.qr(qr_input, { sweeps = 2 }) end)
check.fails("batch dimensions must be positive", function()
    linalg.qr(sm.zeros({ 0, 2, 3 }, { device = device }))
end)
do
    local storage = from_fixture("qr23", "float64")
    local noncontiguous = storage:transpose(1, 2)
    assert(noncontiguous:strides()[1] == 1)
    local orthogonal, upper = linalg.qr(noncontiguous)
    assert_close(orthogonal:matmul(upper), noncontiguous, "non-contiguous QR reconstruction")
    local reduced = math.min(noncontiguous:shape()[1], noncontiguous:shape()[2])
    assert_close(orthogonal:transpose(1, 2):matmul(orthogonal),
        linalg.eye(reduced, { device = device, dtype = "float64" }), "non-contiguous QR orthogonality")
    local tracked = from_fixture("qr32", "float64"):requires_grad_()
    local detached_q, detached_r = sm.no_grad(linalg.qr, tracked)
    assert(not detached_q:requires_grad() and not detached_r:requires_grad())
    assert_close(detached_q:matmul(detached_r), tracked, "no_grad QR reconstruction")
end

-- Eager Jacobi convergence tolerance controls (JIT replay keeps fixed sweeps).
do
    local tolerance_values, tolerance_vectors = linalg.eigh(from_fixture("eigh3"), { tol = 1e-10 })
    expect("eigh3_values", tolerance_values)
    local reconstructed_tol = tolerance_vectors:matmul(diagonal_batch(tolerance_values))
        :matmul(tolerance_vectors:transpose(1, 2))
    assert_close(reconstructed_tol, from_fixture("eigh3"), "eigh tol reconstruction", 1e-8)
    local tol_left, tol_singular, tol_right = linalg.svd(from_fixture("svd23"), { tol = 1e-10 })
    expect("svd23_values", tol_singular)
    assert_close(tol_left:matmul(diagonal_batch(tol_singular)):matmul(tol_right),
        from_fixture("svd23"), "svd tol reconstruction", 1e-8)
    check.fails("linalg.eigh tol must be a positive finite number", function()
        linalg.eigh(eigh32, { tol = 0 })
    end)
    check.fails("linalg.svd tol must be a positive finite number", function()
        linalg.svd(svd_input, { tol = math.huge })
    end)
    check.fails("tol is unavailable during JIT capture or replay", function()
        sm.jit(function(value) return linalg.eigh(value, { tol = 1e-6 }) end)(eigh32)
    end)
end

-- Rank-4 batched decompositions (two leading batch dimensions).
do
    local function higher(name, dtype)
        local entry = higher_rank_fixture[name]
        return sm.tensor(entry.values, entry.shape, { device = device, dtype = dtype or "float64" })
    end
    local function higher_identity(batch_shape, n, dtype)
        local full = {}
        for index = 1, #batch_shape do full[index] = batch_shape[index] end
        full[#full + 1], full[#full + 2] = n, n
        return linalg.eye(n, { device = device, dtype = dtype or "float64" }):expand(full)
    end
    local function higher_diagonal(values)
        local shape = values:shape()
        local n = shape[#shape]
        local full = {}
        for index = 1, #shape - 1 do full[index] = shape[index] end
        full[#full + 1], full[#full + 2] = n, n
        return values:unsqueeze(#shape + 1) * linalg.eye(n,
            { device = device, dtype = values:dtype() }):expand(full)
    end
    local spd = higher("spd_rank4")
    local eigenvalues, eigenvectors = linalg.eigh(spd)
    check.tensor(eigenvalues, { 2, 2, 3 }, higher_rank_fixture.spd_rank4_eigh_values.values, 1e-9)
    local reconstructed = eigenvectors:matmul(higher_diagonal(eigenvalues))
        :matmul(eigenvectors:transpose(3, 4))
    assert_close(reconstructed, spd, "rank-4 eigh reconstruction")
    local orthogonal = eigenvectors:transpose(3, 4):matmul(eigenvectors)
    assert_close(orthogonal, higher_identity({ 2, 2 }, 3), "rank-4 eigh orthogonality")
    local wide = higher("rect_rank4_wide")
    local left, singular, right = linalg.svd(wide)
    check.tensor(singular, { 2, 2, 3 }, higher_rank_fixture.rect_rank4_wide_singular.values, 1e-8)
    assert_close(left:matmul(higher_diagonal(singular)):matmul(right), wide, "rank-4 SVD wide reconstruction")
    assert_close(left:transpose(3, 4):matmul(left), higher_identity({ 2, 2 }, 3), "rank-4 SVD wide left")
    assert_close(right:matmul(right:transpose(3, 4)), higher_identity({ 2, 2 }, 3), "rank-4 SVD wide right")
    local tall = higher("rect_rank4_tall")
    local tall_left, tall_singular, tall_right = linalg.svd(tall)
    check.tensor(tall_singular, { 2, 2, 3 }, higher_rank_fixture.rect_rank4_tall_singular.values, 1e-8)
    assert_close(tall_left:matmul(higher_diagonal(tall_singular)):matmul(tall_right), tall,
        "rank-4 SVD tall reconstruction")
    local q, r = linalg.qr(tall)
    assert_close(q:matmul(r), tall, "rank-4 QR reconstruction")
    assert_close(q:transpose(3, 4):matmul(q), higher_identity({ 2, 2 }, 3), "rank-4 QR orthogonality")
    for batch1 = 1, 2 do
        for batch2 = 1, 2 do
            for row = 1, 3 do
                for column = 1, 3 do
                    if row > column then
                        assert(math.abs(r:get(batch1, batch2, row, column)) == 0,
                            "rank-4 QR R must be upper triangular")
                    end
                end
            end
        end
    end
    local compiled_eigh = sm.jit(linalg.eigh)
    local compiled_values = compiled_eigh(spd)
    check.tensor(compiled_values, { 2, 2, 3 }, higher_rank_fixture.spd_rank4_eigh_values.values, 1e-8)
end

do
    local function lu_check(values, shape, tolerance)
        local matrix = sm.tensor(values, shape, { device = device, dtype = "float64" })
        local pmat, lower, upper = sm.linalg.lu(matrix)
        local rank = #shape
        local rows, columns = shape[rank - 1], shape[rank]
        local k = math.min(rows, columns)
        assert(pmat:shape()[rank - 1] == rows and pmat:shape()[rank] == rows)
        assert(lower:shape()[rank - 1] == rows and lower:shape()[rank] == k)
        assert(upper:shape()[rank - 1] == k and upper:shape()[rank] == columns)
        assert_close(pmat:matmul(lower):matmul(upper), matrix,
            "LU reconstruction " .. table.concat(shape, "x"), tolerance or 1e-10)
        for row = 1, rows do
            for column = 1, k do
                if row == column then
                    assert(math.abs(lower:get(row, column) - 1) <= 1e-10)
                elseif row < column then
                    assert(math.abs(lower:get(row, column)) <= 1e-12)
                end
            end
        end
        for row = 1, k do
            for column = 1, columns do
                if row > column then assert(math.abs(upper:get(row, column)) <= 1e-12) end
            end
        end
        return pmat, lower, upper
    end
    local lu2_p, lu2_l, lu2_u = lu_check({ 4, 1, 2, 3 }, { 2, 2 })
    lu_check({ 1, 2, 3, 4, 5, 6 }, { 3, 2 })
    lu_check({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    lu_check({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }, { 4, 4 })
    local lu_batch = sm.tensor({ 4, 1, 2, 3, 1, 2, 3, 5 }, { 2, 2, 2 }, { device = device, dtype = "float64" })
    local batch_p, batch_l, batch_u = linalg.lu(lu_batch)
    assert(batch_p:shape()[1] == 2 and batch_l:shape()[1] == 2 and batch_u:shape()[1] == 2)
    assert_close(batch_p:matmul(batch_l):matmul(batch_u), lu_batch, "batched LU reconstruction")
    assert_close(sm.lu(lu_batch), batch_p, "top-level lu alias")
    local method_p, method_l, method_u = lu_batch:lu()
    assert_close(method_p:matmul(method_l):matmul(method_u), lu_batch, "Tensor:lu method")
    local compiled_lu = sm.jit(linalg.lu)
    local jit_p, jit_l, jit_u = compiled_lu(lu_batch)
    assert_close(jit_p:matmul(jit_l):matmul(jit_u), lu_batch, "LU JIT reconstruction")
    local mapped_mats = sm.stack({
        sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" }),
        sm.tensor({ 1, 2, 3, 5 }, { 2, 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local mapped_p, mapped_l, mapped_u = sm.vmap(linalg.lu)(mapped_mats)
    assert_close(mapped_p:matmul(mapped_l):matmul(mapped_u), mapped_mats, "LU vmap reconstruction")
    local lu_grad = sm.grad(function(value)
        local _, _, upper = linalg.lu(value)
        return upper:sum()
    end)(sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" }))
    assert(lu_grad:shape()[1] == 2 and lu_grad:shape()[2] == 2 and lu_grad:cast("float32"):isfinite():all():get())
    local lu_noncontiguous = sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" }):transpose(1, 2)
    local nc_p, nc_l, nc_u = linalg.lu(lu_noncontiguous)
    assert_close(nc_p:matmul(nc_l):matmul(nc_u), lu_noncontiguous, "non-contiguous LU reconstruction")
    local lu_f32 = sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float32" })
    local f32_p, f32_l, f32_u = linalg.lu(lu_f32)
    assert_close(f32_p:matmul(f32_l):matmul(f32_u), lu_f32, "LU float32 reconstruction", 2e-5)
    check.fails("linalg.lu matrix is singular", function()
        linalg.lu(sm.zeros({ 2, 2 }, { device = device, dtype = "float64" }))
    end)
    check.fails("at least two dimensions", function() linalg.lu(sm.ones({ 2 })) end)
    check.fails("non-empty matrix", function() linalg.lu(sm.zeros({ 0, 2 })) end)
end
do
    local lu_input = sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
    local lu_tangent = sm.tensor({ 0.2, -0.1, 0.3, 0.4 }, { 2, 2 }, { device = device, dtype = "float64" })
    local primal, tangent = sm.jvp(function(value)
        local _, _, upper = linalg.lu(value)
        return upper:sum()
    end, { lu_input }, { lu_tangent })
    assert(primal:numel() == 1 and tangent:numel() == 1 and tangent:cast("float32"):isfinite():all():get())
    local qr_r_primal, qr_r_tangent = sm.jvp(function(value)
        local _, upper = linalg.qr(value, { mode = "r" })
        return upper:sum()
    end, { lu_input }, { lu_tangent })
    assert(qr_r_primal:numel() == 1 and qr_r_tangent:numel() == 1 and qr_r_tangent:cast("float32"):isfinite():all():get())
    local hessian_vector = sm.grad(function(value)
        local gradient = sm.grad(function(inner)
            local _, _, upper = linalg.lu(inner)
            return upper:sum()
        end)(value)
        return gradient:sum()
    end)(lu_input)
    assert(hessian_vector:shape()[1] == 2 and hessian_vector:shape()[2] == 2
        and hessian_vector:cast("float32"):isfinite():all():get())
end
print("PASS " .. device .. " eigendecomposition, SVD, QR, and LU reconstructions, orthogonality, gradients, JVP/HVP, vmap, and JIT")
