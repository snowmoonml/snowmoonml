-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, dtype)
        return sm.tensor(values, shape, { device = device, dtype = dtype })
    end

    local input = tensor({ 3, 3, 2, 1, 8, 0, -4, 0 }, { 2, 4 }):requires_grad_()
    local top, ids = input:topk(2)
    assert(ids:dtype() == "int64")
    check.tensor(top, { 2, 2 }, { 3, 3, 8, 0 })
    check.tensor(ids, { 2, 2 }, { 1, 2, 1, 2 })
    top:sum():backward()
    check.tensor(input.grad, { 2, 4 }, { 1, 1, 0, 0, 1, 1, 0, 0 })
    local values, permutation = sm.sort(input:detach():transpose(1, 2), 1, { dtype = "int32" })
    assert(permutation:dtype() == "int32")
    check.tensor(values, { 4, 2 }, { 1, -4, 2, 0, 3, 0, 3, 8 })
    check.tensor(permutation, { 4, 2 }, { 4, 3, 3, 2, 1, 4, 2, 1 })
    check.tensor(input:argsort({ descending = true }), { 2, 4 }, { 1, 2, 3, 4, 1, 2, 4, 3 })
    check.tensor(input:topk(1, { largest = false }), { 2, 1 }, { 1, -4 })
    check.tensor(input:topk(0), { 2, 0 }, {})
    check.tensor(sm.zeros({ 0, 3 }, { device = device }):sort(1), { 0, 3 }, {})
    check.fails("selected axis length", function() input:topk(5) end)
    check.fails("selection axis", function() input:sort(0) end)
    check.fails("index dtype", function() input:sort({ dtype = "float32" }) end)

    local signed = tensor({ 0 / 0, -0.0, 0.0, -math.huge, math.huge, 0 / 0 })
    local ordered, signed_ids = signed:sort()
    check.tensor(signed_ids, { 6 }, { 4, 2, 3, 5, 1, 6 })
    assert(1 / ordered:get(2) == -math.huge and 1 / ordered:get(3) == math.huge)
    assert(ordered:isnan():any():get())
    check.tensor(signed:argsort({ descending = true }), { 6 }, { 5, 2, 3, 4, 1, 6 })
    local wide = sm.indices({ 9007199254740993LL, 9007199254740992LL, -9223372036854775807LL,
        9223372036854775807LL }, nil, { device = device })
    local exact, wide_ids = wide:sort()
    check.tensor(wide_ids, { 4 }, { 3, 2, 1, 4 })
    assert(exact:get(3) == 9007199254740993LL and exact:get(4) == 9223372036854775807LL)
    local half = input:detach():cast("bfloat16"):topk(2)
    assert(half:dtype() == "bfloat16")
    check.tensor(half, { 2, 2 }, { 3, 3, 8, 0 })
    check.tensor(tensor({ true, false, false }, nil, "bool"):argsort(), { 3 }, { 2, 3, 1 })
    local double = tensor({ 3.5, 1.25, 3.5, -2 }, nil, "float64")
    local double_values, double_ids = double:sort()
    check.tensor(double_values, { 4 }, { -2, 1.25, 3.5, 3.5 })
    check.tensor(double_ids, { 4 }, { 4, 2, 1, 3 })
    check.tensor(double:argsort({ descending = true }), { 4 }, { 1, 3, 2, 4 })
    local compiled_double = sm.jit(function(x) return x:argsort() end)
    check.tensor(compiled_double(double), { 4 }, { 4, 2, 1, 3 })

    -- Irregular wide rows exercise multiple CUDA merge passes with ties across tiles.
    local flat, expected, expected_ids = {}, {}, {}
    local width = 513
    for row = 1, 3 do
        local buckets = {}
        for column = 1, width do
            local value = (column * column + row * column) % 19
            flat[#flat + 1] = value
            buckets[value] = buckets[value] or {}
            buckets[value][#buckets[value] + 1] = column
        end
        for value = 18, 0, -1 do
            for _, column in ipairs(buckets[value] or {}) do
                expected[#expected + 1], expected_ids[#expected_ids + 1] = value, column
            end
        end
    end
    local rows = tensor(flat, { 3, width }):transpose(1, 2)
    local full, indices = rows:sort(1, { descending = true })
    check.tensor(full:transpose(1, 2):to("cpu"), { 3, width }, expected)
    check.tensor(indices:transpose(1, 2):to("cpu"), { 3, width }, expected_ids)
    local high = tensor({ 2, 4, 3 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 3 })
    check.tensor(high:argsort(), { 1, 1, 1, 1, 1, 1, 1, 1, 1, 3 }, { 1, 3, 2 })
    local compiled = sm.jit(function(x) return sm.topk(x, 2) end)
    local compiled_values, compiled_ids = compiled(input:detach())
    check.tensor(compiled_values, { 2, 2 }, { 3, 3, 8, 0 })
    check.tensor(compiled_ids, { 2, 2 }, { 1, 2, 1, 2 })
    print("PASS " .. device .. " topk, sort and argsort with stable ties, exact int64, strided rows, gradients, and JIT")
end
