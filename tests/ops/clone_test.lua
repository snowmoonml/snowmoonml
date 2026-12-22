-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local base = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 3, 3 })
local dense_view = base:slice(1, 2, 3):transpose(1, 2)
local copy, allocations = check.allocations(sm.clone, dense_view)
assert(allocations == 1 and copy:device() == device and copy:dtype() == "float32")
assert(copy:strides()[1] == 1 and copy:strides()[2] == 3)
check.tensor(copy, { 3, 2 }, { 4, 7, 5, 8, 6, 9 })
assert(copy:version() == 0)
copy:set_(10, 1, 2)
assert(base:get(3, 1) == 7 and base:version() == 0 and copy:version() == 1)
local contiguous = dense_view:clone({ memory_format = "contiguous" })
assert(contiguous:strides()[1] == 2 and contiguous:strides()[2] == 1)
check.tensor(contiguous, { 3, 2 }, { 4, 7, 5, 8, 6, 9 })

local stepped = base:slice(2, 1, 3, 2):transpose(1, 2):clone({ memory_format = "preserve" })
assert(stepped:strides()[1] == 3 and stepped:strides()[2] == 1)
check.tensor(stepped, { 2, 3 }, { 1, 4, 7, 3, 6, 9 })
local expanded = tensor({ 2, 3 }, { 2, 1 }):expand({ 2, 3 })
local expanded_copy = expanded:clone()
expanded_copy:set_(11, 2, 2)
check.tensor(expanded_copy, { 2, 3 }, { 2, 2, 2, 3, 11, 3 })
assert(expanded:get(2, 2) == 3)

local empty = tensor({}, { 3, 0, 2 }):transpose(1, 3)
local empty_copy = empty:clone()
check.tensor(empty_copy, { 2, 0, 3 }, {})
assert(empty_copy:strides()[1] == empty:strides()[1])
check.tensor(tensor({ 5 }, {}):clone(), {}, { 5 })
local wide = tensor({ 9007199254740993LL, -9223372036854775807LL - 1LL }, { 1, 2 }, "int64"):transpose(1, 2)
local wide_copy = wide:clone()
assert(wide_copy:dtype() == "int64")
check.tensor(wide_copy, { 2, 1 }, { 9007199254740993LL, -9223372036854775807LL - 1LL })
local low = tensor({ 1, -1 / math.huge, 2 }, { 3 }, "bfloat16"):slice(1, 2, 2):clone()
assert(low:dtype() == "bfloat16" and 1 / low:get(1) == -math.huge)

local tracked = tensor({ 2, 3 }):requires_grad_()
local fixed = tracked:clone()
local loss = (fixed * fixed):sum()
sm.no_grad(tracked.set_, tracked, 7, 1)
loss:backward()
check.tensor(fixed, { 2 }, { 2, 3 })
check.tensor(tracked.grad, { 2 }, { 4, 6 })

local function squared_copy(x)
    local copied = x:transpose(1, 2):clone()
    return (copied * copied):sum()
end
check.gradient(squared_copy, { base })
check.gradient(sm.jit(squared_copy), { base })
local compiled = sm.jit(function(x)
    return x:clone(), x:clone({ memory_format = "contiguous" })
end)
local first, second = compiled(dense_view)
assert(first:strides()[1] == 1 and second:strides()[1] == 2)
check.tensor(first, { 3, 2 }, { 4, 7, 5, 8, 6, 9 })
check.tensor(second, { 3, 2 }, { 4, 7, 5, 8, 6, 9 })

check.fails("clone options must be a table", function() base:clone(1) end)
check.fails("unknown clone option", function() base:clone({ format = "contiguous" }) end)
check.fails("clone memory_format", function() base:clone({ memory_format = false }) end)

print("PASS " .. device .. " clone layout, independence, exact integer copies, and gradients")
