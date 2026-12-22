-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local input = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2):requires_grad_()
check.tensor(input:cumsum(1), { 3, 2 }, { 1, 4, 3, 9, 6, 15 })
check.tensor(input:cumsum(2), { 3, 2 }, { 1, 5, 2, 7, 3, 9 })
local seed = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 })
input:cumsum(1):backward(seed)
check.tensor(input.grad, { 3, 2 }, { 9, 12, 8, 10, 5, 6 })
check.gradient(function(x) return x:transpose(1, 2):cumsum(2) end, { input:detach() })
local compiled = sm.jit(function(x) return x:cumsum(2) end)
check.tensor(compiled(input), { 3, 2 }, { 1, 5, 2, 7, 3, 9 })
check.tensor(compiled(input * 2), { 3, 2 }, { 2, 10, 4, 14, 6, 18 })

local integers = tensor({ 2147483647, 1, -2 }, nil, "int32")
local wide = sm.cumsum(integers)
assert(wide:dtype() == "int64")
check.tensor(wide, { 3 }, { 2147483647LL, 2147483648LL, 2147483646LL })
check.tensor(integers:cumsum(1, "int32"), { 3 }, { 2147483647, -2147483648, 2147483646 })
check.tensor(tensor({ 1.75, -1.25 }):cumsum(1, "int64"), { 2 }, { 1LL, 0LL })
check.tensor(tensor({ 9007199254740993LL, -1LL, -9007199254740993LL }, nil, "int64"):cumsum(),
    { 3 }, { 9007199254740993LL, 9007199254740992LL, -1LL })
local wrap = tensor({ 9223372036854775807LL, 1LL }, nil, "int64"):cumsum()
assert(wrap:get(2) == -9223372036854775807LL - 1LL)

local narrow = tensor({ 1, 0.00390625, 0.00390625 }, nil, "bfloat16")
assert(narrow:cumsum():dtype() == "bfloat16")
check.tensor(narrow:cumsum(), { 3 }, { 1, 1, 1.0078125 })
check.tensor(narrow:cumsum(1, "float32"), { 3 }, { 1, 1.00390625, 1.0078125 })
check.tensor(tensor({ 16777216, 1, -16777216 }):cumsum(), { 3 }, { 16777216, 16777216, 1 })
local edge = tensor({ 1, math.huge, -math.huge, 2 }):cumsum()
assert(edge:get(1) == 1 and edge:get(2) == math.huge and edge:get(3) ~= edge:get(3) and edge:get(4) ~= edge:get(4))
check.tensor(tensor({}, { 2, 0, 3 }):cumsum(2), { 2, 0, 3 }, {})
check.tensor(tensor({ 1, 2, 3 }, { 1, 1, 1, 1, 1, 1, 1, 1, 3 }):cumsum(9),
    { 1, 1, 1, 1, 1, 1, 1, 1, 3 }, { 1, 3, 6 })
check.fails("cumsum axis", function() input:cumsum() end)
check.fails("numeric tensor", function() tensor({ true, false }, nil, "bool"):cumsum() end)

print("PASS " .. device .. " cumulative sums, strided axes, reverse gradients, exact integers, overflow, and JIT")
