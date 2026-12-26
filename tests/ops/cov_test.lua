-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function t(values, shape, dtype)
    return sm.tensor(values, shape, { dtype = dtype or "float64" })
end

local x = t({ 0, 1, 2, 2, 1, 0 }, { 2, 3 })
check.tensor(sm.cov(x), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
check.tensor(x:cov(), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
check.tensor(sm.linalg.cov(x), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
check.tensor(sm.cov(x, { correction = 0 }), { 2, 2 },
    { 2 / 3, -2 / 3, -2 / 3, 2 / 3 }, 1e-10)
check.tensor(sm.corrcoef(x), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
check.tensor(x:corrcoef(), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
check.tensor(sm.linalg.corrcoef(x), { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
local vector = t({ 1, 2, 3, 4 }, { 4 })
check.tensor(sm.cov(vector), {}, { 5 / 3 }, 1e-10)
check.tensor(sm.corrcoef(vector), {}, { 1 }, 1e-10)
local scalar = sm.tensor({ 4 }, {}, { dtype = "float64" })
check.tensor(sm.cov(scalar, { correction = 0 }), {}, { 0 }, 1e-10)
check.tensor(sm.cov(x, { fweights = sm.indices({ 1, 2, 1 }, { 3 }) }), { 2, 2 },
    { 2 / 3, -2 / 3, -2 / 3, 2 / 3 }, 1e-10)
check.tensor(sm.cov(x, { aweights = t({ 1, 2, 1 }, { 3 }) }), { 2, 2 },
    { 0.8, -0.8, -0.8, 0.8 }, 1e-10)
check.tensor(sm.cov(x, { fweights = sm.indices({ 1, 1, 1 }, { 3 }),
    aweights = t({ 1, 2, 1 }, { 3 }) }), { 2, 2 }, { 0.8, -0.8, -0.8, 0.8 }, 1e-10)
local f32 = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
assert(sm.cov(f32):dtype() == "float32" and sm.corrcoef(f32):dtype() == "float32")
local zero_variance = sm.corrcoef(t({ 1, 1, 1 }, { 3 }))
assert(zero_variance:get() ~= zero_variance:get())
check.fails("scalar, 1D, or 2D", function() sm.cov(t({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })) end)
check.fails("non-negative exact integer", function() sm.cov(x, { correction = -1 }) end)
check.fails("non-negative exact integer", function() sm.cov(x, { correction = 0.5 }) end)
check.fails("integer dtype", function() sm.cov(x, { fweights = t({ 1, 1, 1 }, { 3 }) }) end)
check.fails("match the input dtype", function()
    sm.cov(x, { aweights = sm.indices({ 1, 1, 1 }, { 3 }) })
end)
check.fails("must have shape {3}", function()
    sm.cov(x, { fweights = sm.indices({ 1, 2 }, { 2 }) })
end)
check.fails("must be non-negative", function()
    sm.cov(x, { fweights = sm.indices({ -1, 2, 1 }, { 3 }) })
end)
check.fails("must be non-negative", function()
    sm.cov(x, { aweights = t({ 1, -2, 1 }, { 3 }) })
end)
check.fails("positive total weight", function()
    sm.cov(x, { fweights = sm.indices({ 0, 0, 0 }, { 3 }) })
end)
check.fails("unknown linalg.cov option", function() sm.cov(x, { extra = true }) end)
do
    local batch = sm.stack({ x, x + 1 }, 1)
    local mapped = sm.vmap(function(value) return sm.cov(value) end)(batch)
    for index = 1, 2 do
        local expected = sm.cov(batch:select(1, index))
        check.tensor(mapped:select(1, index), { 2, 2 }, expected:to_table({ flat = true }), 1e-10)
    end
    local compiled = sm.jit(function(value) return sm.cov(value), sm.corrcoef(value) end)
    local cov_jit, corr_jit = compiled(x)
    check.tensor(cov_jit, { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
    check.tensor(corr_jit, { 2, 2 }, { 1, -1, -1, 1 }, 1e-10)
    local weights = sm.indices({ 1, 2, 1 }, { 3 })
    local weighted_jit = sm.jit(function(value, w) return sm.cov(value, { fweights = w }) end)
    check.tensor(weighted_jit(x, weights), { 2, 2 }, { 2 / 3, -2 / 3, -2 / 3, 2 / 3 }, 1e-10)
    local direction = t({ 0.2, -0.1, 0.5, -0.3, 0.4, 0.1 }, { 2, 3 })
    local _, tangent = sm.jvp(function(value) return sm.cov(value):sum() end, { x }, { direction })
    local step = 1e-6
    local numeric = (sm.cov(x + direction * step):sum() - sm.cov(x - direction * step):sum()) / (2 * step)
    assert(math.abs(tangent:get() - numeric:get()) < 1e-6)
    local hessian = sm.grad(function(value)
        return (sm.grad(function(inner) return sm.cov(inner):sum() end)(value) * direction):sum()
    end)(x)
    local _, hvp = sm.jvp(function(value)
        return (sm.grad(function(inner) return sm.cov(inner):sum() end)(value) * direction):sum()
    end, { x }, { direction })
    assert(math.abs(hvp:get() - (hessian * direction):sum():get()) < 1e-6)
end

print("PASS cov/corrcoef values, correction, weights, scalar/1D/2D shapes, dtype, JIT/vmap/JVP/HVP, and validation")
