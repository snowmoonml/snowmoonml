-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end
local tolerance = device == "cuda" and 4e-5 or 2e-6

for _, dtype in ipairs({ "float32", "float64" }) do
    local precision = dtype == "float64" and 1e-10 or tolerance
    local rectangular = {}
    for row = 1, 3 do
        for column = 1, 3 do rectangular[#rectangular + 1] = (row == column and 4 or ((row * 3 + column) % 5 - 2) * 0.25) end
    end
    local matrix = tensor(rectangular, { 1, 3, 3 }, dtype)
    local _, full_values = sm.linalg.svd(matrix, { sweeps = 12 })
    local values = sm.linalg.svdvals(matrix, { sweeps = 12 })
    check.tensor(values, full_values:shape(), full_values:to_table({ flat = true }), precision)
    -- Large Gram path values-only path.
    local large = {}
    for row = 1, 10 do
        for column = 1, 10 do
            large[#large + 1] = row == column and (5 + row * 0.25) or ((row * 7 + column * 3) % 5 - 2) * 0.015
        end
    end
    local big = tensor(large, { 10, 10 }, dtype)
    local _, big_values = sm.linalg.svd(big, { sweeps = 20 })
    local direct_big = sm.linalg.svdvals(big, { sweeps = 20 })
    check.tensor(direct_big, { 10 }, big_values:to_table({ flat = true }), dtype == "float64" and 1e-8 or 2e-4)
    -- Eigvalsh small Jacobi and large Householder/QL values-only paths.
    local small_eigh = sm.linalg.eigvalsh(matrix, { sweeps = 12 })
    local small_reference = sm.linalg.eigh(matrix, { sweeps = 12 })
    check.tensor(small_eigh, small_reference:shape(), small_reference:to_table({ flat = true }), precision)
    local symmetric_large = {}
    for row = 1, 10 do
        for column = 1, 10 do
            local value = (row * 5 + column * 7) % 9 * 0.03
            if row == column then value = value + 3 + row * 0.1 end
            symmetric_large[(row - 1) * 10 + column] = value
        end
    end
    for row = 1, 10 do
        for column = row + 1, 10 do
            local average = (symmetric_large[(row - 1) * 10 + column]
                + symmetric_large[(column - 1) * 10 + row]) * 0.5
            symmetric_large[(row - 1) * 10 + column] = average
            symmetric_large[(column - 1) * 10 + row] = average
        end
    end
    local symmetric = tensor(symmetric_large, { 10, 10 }, dtype)
    local large_eigh = sm.linalg.eigvalsh(symmetric, { sweeps = 20 })
    local large_reference = sm.linalg.eigh(symmetric, { sweeps = 20 })
    check.tensor(large_eigh, { 10 }, large_reference:to_table({ flat = true }), dtype == "float64" and 1e-8 or 2e-4)
    -- Tracked inputs use the differentiable composition path.
    local tracked = tensor(rectangular, { 1, 3, 3 }, dtype):requires_grad_()
    local gradient = sm.grad(function(value) return sm.linalg.svdvals(value, { sweeps = 12 }):sum() end)(tracked)
    assert(gradient:shape()[1] == 1 and gradient:shape()[2] == 3 and gradient:shape()[3] == 3
        and gradient:isfinite():all():get())
    local rank_direct = sm.linalg.matrix_rank(symmetric)
    local rank_reference = sm.linalg.matrix_rank(symmetric, { rtol = 1e-6 })
    assert(tonumber(rank_direct:get()) == 10)
    local condition = sm.linalg.cond(symmetric)
    local expected_condition = sm.linalg.cond(symmetric, { p = 1 })
    assert(condition:isfinite():all():get() and expected_condition:isfinite():all():get())
    local nuclear = sm.linalg.matrix_norm(symmetric, { ord = "nuc" })
    local spectral = sm.linalg.matrix_norm(symmetric, { ord = 2 })
    assert(nuclear:get() >= spectral:get() and spectral:get() > 0)
    local symmetric_tracked = tensor({ 4, 1, 1, 3 }, { 2, 2 }, dtype):requires_grad_()
    local eigen_gradient = sm.grad(function(value)
        return sm.linalg.eigvalsh(value, { sweeps = 8 }):sum()
    end)(symmetric_tracked)
    assert(eigen_gradient:isfinite():all():get())
end

local batched = tensor({ 4, 1, 1, 3, 2, 0.5, 0.5, 2 }, { 2, 2, 2 })
local batched_values = sm.linalg.eigvalsh(batched, { sweeps = 12 })
local batched_reference = sm.linalg.eigh(batched, { sweeps = 12 })
check.tensor(batched_values, { 2, 2 }, batched_reference:to_table({ flat = true }), tolerance)

check.fails("unknown linalg.svdvals option", function()
    sm.linalg.svdvals(batched, { uplo = "L" })
end)
check.fails("unknown linalg.eigvalsh option", function()
    sm.linalg.eigvalsh(batched, { full_matrices = true })
end)
check.fails("sweeps must be a positive exact integer", function()
    sm.linalg.svdvals(batched, { sweeps = 0 })
end)
if device == "cpu" then
    for _, n in ipairs({ 2, 9 }) do
        local entries, scales = {}, { 1e-200, 1e200 }
        for _, scale in ipairs(scales) do
            for row = 1, n do
                for column = 1, n do
                    entries[#entries + 1] = row == column and row * scale or 0
                end
            end
        end
        local matrices = sm.tensor(entries, { #scales, n, n }, { dtype = "float64" })
        local values = sm.linalg.svdvals(matrices)
        for batch, scale in ipairs(scales) do
            for index = 1, n do
                assert(math.abs(values:get(batch, index) / scale - (n + 1 - index)) < 1e-12)
            end
            local symmetric = sm.zeros({ n, n }, { dtype = "float64" })
            symmetric:set_(scale, 1, n)
            symmetric:set_(scale, n, 1)
            local eigenvalues = sm.linalg.eigvalsh(symmetric)
            assert(math.abs(eigenvalues:get(1) / scale + 1) < 1e-12)
            assert(math.abs(eigenvalues:get(n) / scale - 1) < 1e-12)
        end
    end
end

print("PASS " .. device .. " linalg svdvals/eigvalsh direct CPU values-only paths, fallback, gradients, and validation")
