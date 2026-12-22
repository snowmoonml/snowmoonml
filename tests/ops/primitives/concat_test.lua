-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA concat tests") end

local function tensor(values, shape, dtype, tracked)
    return sm.tensor(values, shape, { device = device, dtype = dtype, requires_grad = tracked })
end

local a = tensor({ 1, 2, 3, 4 }, { 2, 2 }, "float32", true):transpose(1, 2)
local b = tensor({ 10, 20 }, { 2, 1 }, "bfloat16", true)
local empty = tensor({}, { 2, 0 }, "float32", true)
local joined, allocations = check.allocations(function() return sm.concat({ a, empty, b, a }, 2) end)
assert(joined:dtype() == "float32" and allocations == 1)
check.tensor(joined, { 2, 5 }, { 1, 3, 10, 1, 3, 2, 4, 20, 2, 4 })
local leaf = tensor({ 1, 2, 3, 4 }, { 2, 2 })
local function loss(x, y, z)
    local result = sm.concat({ x:transpose(1, 2), y, z, x:transpose(1, 2) }, 2)
    return (result * tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, { 2, 5 })):sum()
end
local dx, dy, dz = sm.grad(loss)(leaf, b, empty)
check.tensor(dx, { 2, 2 }, { 5, 15, 7, 17 })
check.tensor(dy, { 2, 1 }, { 3, 8 })
check.tensor(dz, { 2, 0 }, {})
check.tensor(a, { 2, 2 }, { 1, 3, 2, 4 })

local int32 = tensor({ 2147483647 }, nil, "int32")
local wide = tensor({ 9007199254740993LL, -9223372036854775807LL - 1LL }, nil, "int64")
local integers = sm.concat({ int32, wide }, 1)
assert(integers:dtype() == "int64" and integers:get(1) == 2147483647LL)
assert(integers:get(2) == 9007199254740993LL and integers:get(3) == -9223372036854775807LL - 1LL)
local exact = sm.concat({ tensor({ -2147483648, 2147483647 }, nil, "int64"), int32 }, 1,
    { dtype = "int32", casting = "unsafe" })
check.tensor(exact, { 3 }, { -2147483648, 2147483647, 2147483647 })
local boundary = 4611686293305294849LL
local rounded = sm.concat({ tensor({ boundary, -boundary, boundary - 1LL }, nil, "int64") }, 1,
    { dtype = "float32", casting = "unsafe" })
check.tensor(rounded, { 3 }, { 2^62 + 2^39, -(2^62 + 2^39), 2^62 })

local precise = tensor({ 1.00390625, -2.25 }, nil, "float32", true)
local half = tensor({ 3 }, nil, "bfloat16", true)
local lower = sm.concat({ precise, half }, 1, { dtype = "bfloat16", casting = "unsafe" })
assert(lower:dtype() == "bfloat16")
check.tensor(lower, { 3 }, { 1, -2.25, 3 })
lower:backward(tensor({ 1, 2, 3 }))
check.tensor(precise.grad, { 2 }, { 1, 2 })
check.tensor(half.grad, { 1 }, { 3 })

local into_integer = sm.concat({ tensor({ -1.9, 1.9 }, nil, "float32", true), int32 }, 1,
    { dtype = "int64", casting = "unsafe" })
assert(not into_integer:requires_grad())
assert(into_integer:get(1) == -1LL and into_integer:get(2) == 1LL and into_integer:get(3) == 2147483647LL)
local mixed = sm.concat({ precise, int32 }, 1, { dtype = "float32", casting = "unsafe" })
check.tensor(mixed, { 3 }, { 1.00390625, -2.25, 2147483648 })
local promoted = sm.concat({ precise, int32 }, 1)
assert(promoted:dtype() == "float32")
check.tensor(promoted, { 3 }, { 1.00390625, -2.25, 2147483648 })
local promoted_low = sm.concat({ tensor({ 257 }, nil, "int32"), half }, 1)
assert(promoted_low:dtype() == "bfloat16")
check.tensor(promoted_low, { 2 }, { 256, 3 })

local same = sm.concat({ precise, tensor({}, nil, "float32") }, 1)
sm.no_grad(function() same:set_(8, 1) end)
assert(precise:get(1) == 1.00390625)
check.tensor(sm.concat({ tensor({}, { 0, 1 }), tensor({}, { 0, 2 }) }, 2), { 0, 3 }, {})
local rank9 = { 1, 1, 1, 1, 1, 1, 1, 1, 2 }
local high = sm.concat({ tensor({ 1, 2 }, rank9, "bfloat16"), tensor({ 3, 4 }, rank9) }, 9)
check.tensor(high, { 1, 1, 1, 1, 1, 1, 1, 1, 4 }, { 1, 2, 3, 4 })

local replay = sm.jit(function(x, y) return sm.concat({ x, y }, 1) end)
check.tensor(replay(tensor({ 1 }), tensor({ 2 }, nil, "bfloat16")), { 2 }, { 1, 2 })
check.tensor(replay(tensor({ 4 }), tensor({ 9 }, nil, "bfloat16")), { 2 }, { 4, 9 })

check.fails("at least one tensor", function() return sm.concat({}, 1) end)
check.fails("dense array", function() return sm.concat({ [1] = precise, [3] = half }, 1) end)
check.fails("same rank", function() return sm.concat({ precise, b }, 1) end)
check.fails("outside the selected axis", function() return sm.concat({ a, b }, 1) end)
check.fails("concat axis", function() return sm.concat({ precise, half }, 0) end)
check.fails("cannot safely cast int32 to float32", function()
    return sm.concat({ precise, int32 }, 1, { casting = "safe" })
end)
check.fails("cannot safely cast float32 to bfloat16", function()
    return sm.concat({ precise, half }, 1, { dtype = "bfloat16" })
end)
check.fails("cannot safely cast int64 to int32", function() return sm.concat({ wide }, 1, { dtype = "int32" }) end)
check.fails("cast value out of range for int32", function()
    return sm.concat({ wide }, 1, { dtype = "int32", casting = "unsafe" })
end)
for _, value in ipairs({ 2^63, math.huge, -math.huge, 0/0 }) do
    check.fails("cast value out of range for int64", function()
        return sm.concat({ tensor({ value }) }, 1, { dtype = "int64", casting = "unsafe" })
    end)
end
if device == "cuda" then
    check.fails("tensor devices must match", function() return sm.concat({ precise, sm.tensor({ 1 }) }, 1) end)
end

print("PASS " .. device .. " concat values, variadic gradients, promotion, and checked casts")
