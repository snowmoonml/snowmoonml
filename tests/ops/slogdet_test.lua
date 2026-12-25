-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function test_case(dtype, tolerance)
    local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = dtype })
    local sign, logabs = sm.linalg.slogdet(matrix)
    check.tensor(sign, {}, { -1 }, tolerance)
    check.tensor(logabs, {}, { math.log(2) }, tolerance)
    local identity = sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }, { dtype = dtype })
    local isign, ilog = sm.linalg.slogdet(identity)
    check.tensor(isign, {}, { 1 }, tolerance)
    check.tensor(ilog, {}, { 0 }, tolerance)
    local singular = sm.tensor({ 1, 2, 2, 4 }, { 2, 2 }, { dtype = dtype })
    local ssign, slog = sm.linalg.slogdet(singular)
    assert(ssign:get() == 0 and slog:get() == -math.huge)
    local batched = sm.tensor({ 1, 0, 0, 1, 1, 0, 0, -2, 2, 0, 0, 2, 1, 2, 2, 4 },
        { 2, 2, 2, 2 }, { dtype = dtype })
    local bsign, blog = sm.linalg.slogdet(batched)
    assert(bsign:shape()[1] == 2 and bsign:shape()[2] == 2)
    check.tensor(bsign, { 2, 2 }, { 1, -1, 1, 0 }, tolerance)
    check.tensor(blog:slice(1, 1, 1):slice(2, 1, 1), { 1, 1 }, { 0 }, tolerance)
    local gradient = sm.grad(function(x)
        local _, value = sm.linalg.slogdet(x)
        return value
    end)(matrix)
    assert(gradient:cast("float32"):isfinite():all():get())
end
test_case("float64", 1e-10)
test_case("float32", 1e-5)
check.fails("square matrix", function() sm.linalg.slogdet(sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })) end)
check.fails("non-empty", function() sm.linalg.slogdet(sm.zeros({ 0, 0 })) end)
print("PASS linalg.slogdet 2D/batched/singular/dtype/gradients/validation")
