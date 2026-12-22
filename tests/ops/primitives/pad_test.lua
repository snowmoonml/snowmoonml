-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local input = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2):requires_grad_()
local widths = { { 1, 0 }, { 2, 1 } }
local padded, allocations = check.allocations(sm.pad, input, widths, { value = -2 })
assert(allocations == 1 and padded:device() == device and padded:dtype() == "float32")
check.tensor(padded, { 4, 5 }, {
    -2, -2, -2, -2, -2,
    -2, -2, 1, 4, -2,
    -2, -2, 2, 5, -2,
    -2, -2, 3, 6, -2,
})
local weights = sm.arange(1, 21, { device = device, dtype = "float32" }):reshape({ 4, 5 })
local objective = (padded * weights):sum()
objective:backward()
check.tensor(input.grad, { 3, 2 }, { 8, 9, 13, 14, 18, 19 })

local compiled = sm.jit(function(x) return x:pad({ { 1, 2 } }) end)
check.tensor(compiled(tensor({ 1, 2 })), { 5 }, { 0, 1, 2, 0, 0 })
check.tensor(compiled(tensor({ 3, 4 })), { 5 }, { 0, 3, 4, 0, 0 })
local identity = tensor({ 9 }, {})
local cloned = identity:pad({})
cloned:set_(10)
assert(identity:get() == 9 and cloned:get() == 10)
local empty = tensor({}, { 0, 2 }):requires_grad_()
local filled = empty:pad({ { 1, 1 }, { 0, 0 } }, { value = 3 })
check.tensor(filled, { 2, 2 }, { 3, 3, 3, 3 })
filled:sum():backward()
check.tensor(empty.grad, { 0, 2 }, {})
check.tensor(empty:pad({ { 0, 0 }, { 1, 0 } }), { 0, 3 }, {})
local exact = tensor({ 9007199254740993LL }, nil, "int64"):pad({ { 1, 1 } }, { value = -9007199254740993LL })
assert(exact:dtype() == "int64" and exact:get(1) == -9007199254740993LL and exact:get(2) == 9007199254740993LL)
local boolean = tensor({ false }, nil, "bool"):pad({ { 1, 0 } }, { value = true })
assert(boolean:dtype() == "bool" and boolean:get(1) and not boolean:get(2))
local bf16 = tensor({ 0.25 }, nil, "bfloat16"):pad({ { 1, 0 } }, { value = 0.5 })
assert(bf16:dtype() == "bfloat16")
check.tensor(bf16, { 2 }, { 0.5, 0.25 })
local negative_zero = tensor({ 5 }):pad({ { 1, 0 } }, { value = -1 / math.huge })
assert(1 / negative_zero:get(1) == -math.huge)

check.fails("pair for each tensor axis", function() input:pad({ { 1, 2 } }) end)
check.fails("non-negative integers", function() input:pad({ { -1, 0 }, { 1, 0 } }) end)
check.fails("exact int64 value", function() exact:pad({ { 1, 0 } }, { value = 0.5 }) end)

print("PASS " .. device .. " typed asymmetric padding, views, gradients, empty axes, and JIT")
