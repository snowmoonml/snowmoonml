-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")
local memory = require("snowmoon.core.memory")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function same(actual, expected)
    if type(expected) == "table" then
        assert(type(actual) == "table" and #actual == #expected, "incorrect Lua table shape")
        for index, value in ipairs(expected) do same(actual[index], value) end
    else
        assert(actual == expected, ("expected %s, got %s"):format(tostring(expected), tostring(actual)))
    end
end

local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local transposed = matrix:transpose(1, 2)
local readback = sm.to_table(transposed)
same(readback, { { 1, 4 }, { 2, 5 }, { 3, 6 } })
same(transposed:to_table({ flat = true }), { 1, 4, 2, 5, 3, 6 })
readback[1][1] = 100
assert(matrix:get(1, 1) == 1 and matrix:version() == 0 and matrix:requires_grad())
local loss = (matrix * matrix):sum()
loss:backward()
check.tensor(matrix.grad, { 2, 3 }, { 2, 4, 6, 8, 10, 12 })

same(matrix:slice(2, 1, 3, 2):to_table(), { { 1, 3 }, { 4, 6 } })
same(matrix:select(2, 2):to_table(), { 2, 5 })
same(tensor({ 1, 4 }, { 2, 1 }):expand({ 2, 3 }):to_table(), { { 1, 1, 1 }, { 4, 4, 4 } })
same(tensor({ 3 }, {}):to_table(), 3)
same(tensor({ 3 }, {}):to_table({ flat = true }), { 3 })
same(tensor({}, { 0, 2, 3 }):to_table(), {})
local empty = tensor({}, { 2, 1, 0, 3 })
same(empty:to_table(), { { {} }, { {} } })
same(empty:to_table({ flat = true }), {})

local wide = tensor({ 1LL, 9007199254740993LL, -9223372036854775807LL - 1LL }, { 3, 1 }, "int64")
local exact = wide:transpose(1, 2):to_table({ flat = true })
assert(ffi.istype("int64_t", exact[1]) and ffi.istype("int64_t", exact[2]) and ffi.istype("int64_t", exact[3]))
same(exact, { 1LL, 9007199254740993LL, -9223372036854775807LL - 1LL })
local low = tensor({ 1.003, -1 / math.huge, 0 / 0 }, nil, "bfloat16"):to_table()
assert(low[1] == 1 and 1 / low[2] == -math.huge and low[3] ~= low[3])

local shape = {}
for axis = 1, 1000 do shape[axis] = 1 end
local deeply_nested = tensor({ 9 }, shape):to_table()
for _ = 1, #shape do deeply_nested = deeply_nested[1] end
assert(deeply_nested == 9)

check.fails("to_table expects a tensor", function() sm.to_table({ 1 }) end)
check.fails("to_table options must be a table", function() matrix:to_table(true) end)
check.fails("unknown to_table option", function() matrix:to_table({ order = "row" }) end)
check.fails("to_table flat must be a boolean", function() matrix:to_table({ flat = 1 }) end)
check.fails("reading tensor values", function()
    sm.jit(function(input) return input:to_table() end)(matrix)
end)

local copy, transfers, bytes = memory.copy, 0, 0
memory.copy = function(destination, destination_device, source, source_device, length, ...)
    if destination_device == "cpu" and source_device == "cuda" then
        transfers, bytes = transfers + 1, bytes + length
    end
    return copy(destination, destination_device, source, source_device, length, ...)
end
local ok, problem = pcall(function()
    same(matrix:to_table(), { { 1, 2, 3 }, { 4, 5, 6 } })
    same(transposed:to_table({ flat = true }), { 1, 4, 2, 5, 3, 6 })
    same(empty:to_table({ flat = true }), {})
end)
memory.copy = copy
assert(ok, problem)
if device == "cuda" then
    assert(transfers == 2 and bytes == 48, "expected one bulk transfer per nonempty CUDA tensor")
else
    assert(transfers == 0)
end

print("PASS " .. device .. " Lua table conversion, view order, exact int64 values, and bulk transfer")
