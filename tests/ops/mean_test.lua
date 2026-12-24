-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local transposed = x:transpose(1, 2)
check.tensor(sm.mean(transposed), {}, { 3.5 })
check.tensor(x:mean(2), { 2 }, { 2, 5 })
check.tensor(transposed:mean(2, true), { 3, 1 }, { 2.5, 3.5, 4.5 })
check.tensor(x:mean(nil, true), { 1, 1 }, { 3.5 })
check.tensor(sm.tensor({ 7 }, {}):mean(), {}, { 7 })
check.tensor(sm.tensor({ 3 }, { 1 }):expand({ 16 }):mean(), {}, { 3 })
check.tensor(sm.tensor({ 4, 6 }, { 1, 1, 1, 1, 1, 1, 1, 1, 2 }):mean(), {}, { 5 })
check.fails("dimension out of range", function() x:mean(3) end)
check.fails("mean output dtype", function() x:mean(nil, false, "int32") end)

local large = sm.tensor({ 3e38, 3e38 })
check.tensor(large:mean(), {}, { large:get(1) })
local empty = sm.tensor({}, { 2, 0 }):requires_grad_()
check.tensor(empty:mean(1), { 0 }, {})
local empty_rows = empty:mean(2)
assert(empty_rows:shape()[1] == 2)
for row = 1, 2 do assert(empty_rows:get(row) ~= empty_rows:get(row)) end
empty_rows:sum():backward()
check.tensor(empty.grad, { 2, 0 }, {})
local nan = sm.tensor({ 1, 0 / 0, 2 }):mean():get()
assert(nan ~= nan)

local integers = sm.indices({ 1, 2 })
check.fails("explicit floating-point dtype", function() integers:mean() end)
check.tensor(integers:mean(nil, false, "float32"), {}, { 1.5 })
local wide = sm.indices({ 16777217LL, -16777216LL }, nil, { dtype = "int64" })
check.tensor(wide:mean(nil, false, "float32"), {}, { 0 })

local low = x:cast("bfloat16"):requires_grad_()
local mean = low:mean(2)
assert(mean:dtype() == "bfloat16")
check.tensor(mean, { 2 }, { 2, 5 })
mean:backward(sm.tensor({ 3, 6 }))
assert(low.grad:dtype() == "float32")
check.tensor(low.grad, { 2, 3 }, { 1, 1, 1, 2, 2, 2 })
assert(low:mean(nil, false, "float32"):dtype() == "float32")
local rounded = sm.tensor({ 1.003, 1.01 }):mean(nil, false, "bfloat16")
assert(rounded:dtype() == "bfloat16")
check.tensor(rounded, {}, { 1 })

check.gradient(sm.mean, { transposed })
local compiled = sm.jit(function(input) return input:mean(2, true) end)
check.gradient(compiled, { transposed })

do
    -- Rank-1/2/3 fast paths must match double accumulation without rounding
    -- an intermediate stored sum back to float32.
    local rounding = sm.tensor({ 16777218, 1, 2 })
    assert(rounding:mean():get() == sm.tensor({ 5592407 }, {}):get(), "mean rounded an intermediate sum")

    local values = {}
    for index = 1, 24 do values[index] = (index - 12) / 4 end
    local base = sm.tensor(values, { 2, 3, 4 })
    local transposed = base:transpose(1, 3) -- { 4, 3, 2 }
    local contiguous = transposed:contiguous()
    local reduced = transposed:mean({ 2, 3 })
    local reference = contiguous:mean({ 2, 3 })
    assert(reduced:dtype() == "float32" and reference:dtype() == "float32")
    check.tensor(reduced, { 4 }, reference:to_table({ flat = true }), 1e-6)
    check.tensor(transposed:mean(3, true), { 4, 3, 1 }, contiguous:mean(3, true):to_table({ flat = true }), 1e-6)
    local sliced = base:slice(3, 1, 4, 2)
    check.tensor(sliced:mean(), {}, { sliced:contiguous():mean():get() }, 1e-6)

    local low = transposed:cast("bfloat16")
    local low_contiguous = low:contiguous()
    check.tensor(low:mean(3), { 4, 3 }, low_contiguous:mean(3):to_table({ flat = true }), 1e-6)
    check.tensor(low:mean({ 2, 3 }), { 4 }, low_contiguous:mean({ 2, 3 }):to_table({ flat = true }), 1e-6)

    local integers = sm.indices({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })
    local int_mean = integers:transpose(1, 3):mean(3, false, "float64")
    assert(int_mean:dtype() == "float64")
    check.tensor(int_mean, { 2, 2 }, { 3, 5, 4, 6 }, 1e-12)
    local int_float = integers:transpose(1, 3):mean({ 2, 3 }, true, "float32")
    check.tensor(int_float, { 2, 1, 1 }, { 4, 5 }, 1e-6)

    local empty = sm.tensor({}, { 2, 0, 3 })
    check.tensor(empty:mean(1), { 0, 3 }, {})
    local empty_rows = empty:mean(2)
    assert(empty_rows:shape()[1] == 2 and empty_rows:shape()[2] == 3)
    for row = 1, 2 do
        for column = 1, 3 do assert(empty_rows:get(row, column) ~= empty_rows:get(row, column)) end
    end
end
