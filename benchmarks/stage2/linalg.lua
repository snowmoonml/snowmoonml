-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Conditioning/accuracy and scalability evidence for iterative/direct linalg.
-- Usage: luajit benchmarks/stage2/linalg.lua [cpu|cuda]

local sm = require("snowmoon")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(samples)
    table.sort(samples)
    return samples[math.floor((#samples + 1) / 2)]
end

local function max_abs(tensor)
    return tensor:abs():max():get()
end

local function identity(n, dtype)
    return sm.linalg.eye(n, { device = device, dtype = dtype })
end

local function diagonal_matrix(values)
    local n = #values
    local data = {}
    for row = 1, n do
        for column = 1, n do
            data[(row - 1) * n + column] = row == column and values[row] or 0
        end
    end
    return sm.tensor(data, { n, n }, { device = device, dtype = "float64" })
end

local function hilbert(n, dtype)
    local data = {}
    for row = 1, n do
        for column = 1, n do data[(row - 1) * n + column] = 1 / (row + column - 1) end
    end
    return sm.tensor(data, { n, n }, { device = device, dtype = dtype })
end

local function orthogonal(n)
    local data = {}
    local seed = 17
    for index = 1, n * n do
        seed = (seed * 1103515245 + 12345) % 2147483648
        data[index] = (seed / 2147483648 - 0.5) * 2
    end
    local matrix = sm.tensor(data, { n, n }, { device = device, dtype = "float64" })
    local q = sm.linalg.qr(matrix)
    return q
end

local failures = 0
local function check(label, condition, value, bound)
    local ok = condition and value <= bound
    if not ok then failures = failures + 1 end
    print(("STAGE2 linalg %s passed=%s value=%.9g bound=%.9g"):format(
        label, tostring(ok), value, bound))
end

local q = orthogonal(4)
for _, n in ipairs({ 4, 8 }) do
    local matrix = hilbert(n, "float64")
    local inverse = sm.linalg.inv(matrix)
    local residual = max_abs(matrix:matmul(inverse) - identity(n, "float64"))
    local bound = n == 4 and 1e-10 or 1e-5
    check(("hilbert_inv_n%d_float64"):format(n), true, residual, bound)
    local solution = sm.linalg.solve(matrix, identity(n, "float64"))
    local solve_residual = max_abs(matrix:matmul(solution) - identity(n, "float64"))
    check(("hilbert_solve_n%d_float64"):format(n), true, solve_residual, bound)
end
do
    local matrix = hilbert(4, "float32")
    local inverse = sm.linalg.inv(matrix)
    local residual = max_abs(matrix:matmul(inverse) - identity(4, "float32"))
    check("hilbert_inv_n4_float32", true, residual, 2e-3)
end

-- Known spectrum with condition number 1e6; ordering and orthogonality checked independently.
local eigenvalues = { 1e-6, 1e-4, 1e-2, 1 }
local symmetric = q:matmul(diagonal_matrix(eigenvalues)):matmul(q:transpose(1, 2))
do
    local values, vectors = sm.linalg.eigh(symmetric)
    local reconstruction = max_abs(vectors:matmul(sm.linalg.diag(values))
        :matmul(vectors:transpose(1, 2)) - symmetric)
    local orthogonality = max_abs(vectors:transpose(1, 2):matmul(vectors) - identity(4, "float64"))
    check("ill_conditioned_eigh_reconstruction", true, reconstruction, 1e-10)
    check("ill_conditioned_eigh_orthogonality", true, orthogonality, 1e-10)
    local spectral = 0
    local actual = values:to("cpu"):to_table({ flat = true })
    for index = 1, 4 do spectral = math.max(spectral, math.abs(actual[index] - eigenvalues[index])) end
    check("ill_conditioned_eigh_eigenvalues", true, spectral, 1e-10)
end
do
    local singular_values = { 1, 1e-2, 1e-4, 1e-6 }
    local matrix = q:matmul(diagonal_matrix(singular_values)):matmul(q:transpose(1, 2))
    local left, singular, right = sm.linalg.svd(matrix)
    local reconstruction = max_abs(left:matmul(sm.linalg.diag(singular)):matmul(right) - matrix)
    local orthogonality = max_abs(left:transpose(1, 2):matmul(left) - identity(4, "float64"))
    check("ill_conditioned_svd_reconstruction", true, reconstruction, 1e-10)
    check("ill_conditioned_svd_orthogonality", true, orthogonality, 1e-10)
end
do
    local repeated = q:matmul(diagonal_matrix({ 2, 2, 1, 1 })):matmul(q:transpose(1, 2))
    local values, vectors = sm.linalg.eigh(repeated)
    local reconstruction = max_abs(vectors:matmul(sm.linalg.diag(values))
        :matmul(vectors:transpose(1, 2)) - repeated)
    check("repeated_eigenvalue_reconstruction", true, reconstruction, 1e-10)
end

-- Deterministic 8x8 float32 timing samples.
local function symmetric_float32(n)
    local data, seed = {}, 29
    for row = 1, n do
        for column = 1, n do
            seed = (seed * 1103515245 + 12345) % 2147483648
            local value = (seed / 2147483648 - 0.5) * 2
            data[(row - 1) * n + column] = value
        end
    end
    local matrix = sm.tensor(data, { n, n }, { device = device, dtype = "float32" })
    return ((matrix + matrix:transpose(1, 2)) / 2):contiguous()
end
local matrix8 = symmetric_float32(8)
local function timed(fn, runs)
    local samples = {}
    for _ = 1, runs do
        synchronize()
        local start = now()
        fn()
        synchronize()
        samples[#samples + 1] = now() - start
    end
    return median(samples)
end
local eigh_ms = timed(function() sm.linalg.eigh(matrix8) end, 5)
local svd_ms = timed(function() sm.linalg.svd(matrix8) end, 5)
local qr_ms = timed(function() sm.linalg.qr(matrix8) end, 5)
local lu_ms = timed(function() sm.linalg.lu(matrix8) end, 5)
print(("STAGE2 linalg timing_ms device=%s n=8 eigh=%.4f svd=%.4f qr=%.4f lu=%.4f")
    :format(device, eigh_ms, svd_ms, qr_ms, lu_ms))
if device == "cpu" then
    local matrix32 = symmetric_float32(32)
    local values32, vectors32 = sm.linalg.eigh(matrix32)
    local reconstruction32 = max_abs(vectors32:matmul(sm.linalg.diag(values32))
        :matmul(vectors32:transpose(1, 2)) - matrix32)
    local orthogonality32 = max_abs(vectors32:transpose(1, 2):matmul(vectors32)
        - identity(32, "float32"))
    check("large_eigh_n32_reconstruction", true, reconstruction32, 5e-4)
    check("large_eigh_n32_orthogonality", true, orthogonality32, 5e-4)
    local eigh32_ms = timed(function() sm.linalg.eigh(matrix32) end, 5)
    print(("STAGE2 linalg timing_ms device=cpu n=32 eigh=%.4f"):format(eigh32_ms))
    local left32, singular32, right32 = sm.linalg.svd(matrix32)
    local svd_reconstruction32 = max_abs(left32:matmul(sm.linalg.diag(singular32)):matmul(right32) - matrix32)
    local svd_left_orthogonality32 = max_abs(left32:transpose(1, 2):matmul(left32)
        - identity(32, "float32"))
    local svd_right_orthogonality32 = max_abs(right32:matmul(right32:transpose(1, 2))
        - identity(32, "float32"))
    check("large_svd_n32_reconstruction", true, svd_reconstruction32, 5e-4)
    check("large_svd_n32_left_orthogonality", true, svd_left_orthogonality32, 5e-4)
    check("large_svd_n32_right_orthogonality", true, svd_right_orthogonality32, 5e-4)
    local svd32_ms = timed(function() sm.linalg.svd(matrix32) end, 5)
    print(("STAGE2 linalg timing_ms device=cpu n=32 svd=%.4f"):format(svd32_ms))
end
assert(failures == 0, "linalg conditioning benchmark had failures")
print("STAGE2 linalg conditioning passed device=" .. device)
