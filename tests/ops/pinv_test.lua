-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function test_dtype(format, tolerance)
    local options = { dtype = format }
    local a = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options)
    local direct, allocations = check.allocations(sm.linalg.pinv, a)
    assert(allocations == 4, "CPU SVD pinv should allocate only its SVD temporaries and output")
    check.tensor(direct:to("cpu"), { 2, 2 }, { -2, 1, 1.5, -0.5 }, tolerance)
    check.tensor(sm.linalg.pinv(a):to("cpu"), { 2, 2 }, { -2, 1, 1.5, -0.5 }, tolerance)
    local rank_def = sm.tensor({ 1, 2, 2, 4 }, { 2, 2 }, options)
    check.tensor(sm.linalg.pinv(rank_def):to("cpu"), { 2, 2 }, { 0.04, 0.08, 0.08, 0.16 }, tolerance)
    local tall = sm.tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 }, options)
    local wide = tall:transpose(1, 2)
    local tall_pinv = sm.linalg.pinv(tall)
    local wide_pinv = sm.linalg.pinv(wide)
    assert(tall_pinv:shape()[1] == 2 and tall_pinv:shape()[2] == 3)
    assert(wide_pinv:shape()[1] == 3 and wide_pinv:shape()[2] == 2)
    assert((tall_pinv - wide_pinv:transpose(1, 2)):abs():max():get() <= tolerance)
    assert((tall:matmul(tall_pinv):abs():max():get() <= 1 + tolerance))
    local batched = sm.tensor({ 1, 2, 3, 4, 2, 0, 0, 4, 1, 0, 0, 1, 0, 1, 1, 0 },
        { 2, 2, 2, 2 }, options)
    local inverse = sm.linalg.pinv(batched)
    assert(inverse:shape()[1] == 2 and inverse:shape()[2] == 2
        and inverse:shape()[3] == 2 and inverse:shape()[4] == 2)
    local product = batched:matmul(inverse)
    local identity = product:clone()
    for batch1 = 1, 2 do
        for batch2 = 1, 2 do
            local block = product:select(1, batch1):select(1, batch2)
            local eye = sm.linalg.eye(2, { dtype = format })
            assert((block - eye):abs():max():get() <= tolerance)
        end
    end
    local near_singular = sm.tensor({ 1, 0, 0, 1e-3 }, { 2, 2 }, options)
    local thresholded = sm.linalg.pinv(near_singular, { rcond = 0.1 })
    check.tensor(thresholded:to("cpu"), { 2, 2 }, { 1, 0, 0, 0 }, tolerance)
    check.tensor(sm.linalg.pinv(near_singular, { rtol = 0.1 }):to("cpu"),
        { 2, 2 }, { 1, 0, 0, 0 }, tolerance)
    check.tensor(sm.linalg.pinv(near_singular, { atol = 0.1 }):to("cpu"),
        { 2, 2 }, { 1, 0, 0, 0 }, tolerance)
    check.tensor(sm.linalg.pinv(near_singular, { rtol = 0 }):to("cpu"),
        { 2, 2 }, { 1, 0, 0, 1000 }, tolerance)
    local symmetric_indef = sm.tensor({ -2, 0, 0, 4 }, { 2, 2 }, options)
    check.tensor(sm.linalg.pinv(symmetric_indef, { hermitian = true }):to("cpu"),
        { 2, 2 }, { -0.5, 0, 0, 0.25 }, tolerance)
    check.tensor(sm.linalg.pinv(symmetric_indef, { hermitian = true, atol = 3 }):to("cpu"),
        { 2, 2 }, { 0, 0, 0, 0.25 }, tolerance)
    local generated = sm.grad(function(x)
        return (sm.linalg.pinv(x):mul(sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options))):sum()
    end)(a)
    assert(generated:cast("float32"):isfinite():all():get())
end

test_dtype("float64", 1e-10)
test_dtype("float32", 2e-4)
check.fails("at least two dimensions", function() sm.linalg.pinv(sm.tensor({ 1, 2 })) end)
check.fails("non-empty matrix", function() sm.linalg.pinv(sm.zeros({ 0, 2 })) end)
check.fails("unknown linalg.pinv option", function() sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }), { extra = 1 }) end)
check.fails("rcond must be positive", function()
    sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }), { rcond = 0 })
end)
check.fails("rcond and rtol cannot be combined", function()
    sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }), { rcond = 0.1, rtol = 0.1 })
end)
check.fails("atol must be non-negative and finite", function()
    sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }), { atol = -1 })
end)
check.fails("hermitian input must be square", function()
    sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 }, { dtype = "float64" }), { hermitian = true })
end)
check.fails("hermitian must be a boolean", function()
    sm.linalg.pinv(sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }), { hermitian = 1 })
end)
print("PASS linalg.pinv 2D/tall/wide/batched, rank-deficient, rcond, gradients, and validation")
