-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local reference = require("tests.reference")
local compiler = require("snowmoon.backend.cuda.compiler")
local gradients = require("snowmoon.ops.gradients")

local function values(shape)
    local count = 1
    for _, extent in ipairs(shape) do count = count * extent end
    local data = {}
    for i = 1, count do
        data[i] = (i % 5 - 2) * (i % 7 == 1 and 1e4 or 0.001 * i)
    end
    return sm.tensor(data, shape, { device = "cuda" })
end

local launches, enqueue = 0, compiler.enqueue
compiler.enqueue = function(name, ...)
    if name == "sm_mul_sum_kernel" then launches = launches + 1 end
    return enqueue(name, ...)
end

local function equal(actual, expected)
    local host = expected:to("cpu")
    check.tensor(actual:to("cpu"), host:shape(), reference.values(host))
end

local function case(a, b, seed, expected_launches)
    local expected_a = gradients.to_shape(seed * b, a:shape())
    local expected_b = type(b) ~= "number" and gradients.to_shape(seed * a, b:shape())
    local before = launches
    a:requires_grad_()
    if expected_b then b:requires_grad_() end
    (a * b):backward(seed)
    assert(launches - before == expected_launches, "incorrect fused multiply-sum dispatch")
    equal(a.grad, expected_a)
    if expected_b then equal(b.grad, expected_b) end
end

case(values({ 64, 1 }), values({ 32, 3 }):select(2, 2), values({ 32, 64 }):transpose(1, 2), 2)
case(values({ 1, 7 }), values({ 11, 1 }), values({ 11, 1 }):expand({ 11, 7 }), 2)
case(values({ 8, 3 }), values({ 3 }), values({ 9, 3 }):slice(1, 2, 9), 1)
case(values({ 8, 3 }), 2, values({ 8, 3 }), 0)
case(values({ 0, 3 }), values({ 3 }), values({ 0, 3 }), 0)
case(values({ 129, 1 }), values({ 3 }), values({ 129, 3 }), 0)

local before = launches
local column, row = values({ 7, 1 }), values({ 9 })
local a, b = sm.grad(function(x, y) return (x * y):sum() end)(column, row)
local seed = values({ 7, 9 }) * 0 + 1
equal(a, (seed * row):sum(2, true))
equal(b, (seed * column):sum(1))
assert(launches - before == 2, "functional grad did not use both fused reductions")

compiler.enqueue = enqueue
print("PASS CUDA broadcast multiply backward reductions, strided inputs, and fallbacks")
