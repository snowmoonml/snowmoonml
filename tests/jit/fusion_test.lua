-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, requires_grad = tracked })
    end

    local function pointwise(a, b)
        local shifted = a * 2 + b
        return (shifted:abs() + 1):log()
    end
    local fused = sm.jit(pointwise)
    local x = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }):transpose(1, 2)
    local row = tensor({ 1, -2, 3 }, { 1, 3 })
    local reference, unfused_count = check.allocations(pointwise, x, row)
    local result, fused_count = check.allocations(fused, x, row)
    assert(unfused_count == 5 and fused_count == 1, "pointwise chain did not fuse")
    for i = 1, 2 do
        for j = 1, 3 do assert(result:get(i, j) == reference:get(i, j)) end
    end

    local reversed = tensor({ 6, 5, 4, 3, 2, 1 }, { 3, 2 }):transpose(1, 2)
    local replay = fused(reversed, row)
    assert(replay:get(1, 1) == pointwise(reversed, row):get(1, 1))

    local tracked = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, true):transpose(1, 2)
    local tracked_result, taped_count = check.allocations(fused, tracked, row)
    assert(taped_count == unfused_count and tracked_result:requires_grad())
    local plain, inference_count = check.allocations(function() return sm.no_grad(fused, tracked, row) end)
    assert(inference_count == 1 and not plain:requires_grad())
    check.gradient(fused, { x, row })

    local mask = tensor({ 1, 0, 1 }, { 1, 3 })
    local choice = sm.jit(function(a, b)
        return sm.where(a, b * 2, -3) + 1
    end)
    check.tensor(choice(mask, x), { 2, 3 }, { 3, -2, 11, 5, -2, 13 })

    local boundary = sm.jit(function(a)
        local first = a + 1
        return first, (first * 2):abs():sum(2) - 1
    end)
    local first, last = boundary(x)
    check.tensor(first, { 2, 3 }, { 2, 4, 6, 3, 5, 7 })
    check.tensor(last, { 2 }, { 23, 29 })

    local offset = sm.jit(function(a) return -(a + 1) end)
    local consecutive = x:transpose(1, 2)
    check.tensor(offset(consecutive:select(1, 1)), { 2 }, { -2, -3 })
    check.tensor(offset(consecutive:select(1, 3)), { 2 }, { -6, -7 })

    local rounding = sm.jit(function(a) return (a + 16777216) - 16777216 end)
    check.tensor(rounding(tensor({ 1, 2, -1 })), { 3 }, { 0, 2, -1 })
    assert(rounding(tensor({ 1 }, {})):get() == 0)
    assert(rounding(tensor({}, { 2, 0 })):numel() == 0)

    local broadcast_change = sm.jit(function(a, b) return (a * 2 + b):abs() end)
    check.tensor(broadcast_change(tensor({ 1 }), tensor({ 1, 2, -3 })), { 3 }, { 3, 4, 1 })

    print("PASS " .. device .. " pointwise fusion, allocation reduction, and gradient parity")
end
