-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

local function array_equals(actual, expected)
    assert(#actual == #expected, "wrong number of dimensions")
    for dimension = 1, #expected do
        assert(actual[dimension] == expected[dimension], "wrong value at dimension " .. dimension)
    end
end

local function fails(expected, fn)
    local ok, message = pcall(fn)
    assert(not ok and message:find(expected, 1, true), tostring(message))
end

local values, shape = { 1, 2, 3, 4, 5, 6 }, { 2, 3 }
local matrix = sm.tensor(values, shape, { dtype = "float32", device = "cpu" })
values[1], shape[1] = 100, 100
assert(matrix:dtype() == "float32" and matrix:device() == "cpu")
assert(matrix:get(1, 1) == 1 and matrix:get(2, 3) == 6 and matrix:numel() == 6)
array_equals(matrix:shape(), { 2, 3 })
array_equals(matrix:strides(), { 3, 1 })

local transposed = matrix:transpose(1, 2)
local metadata = transposed:strides()
metadata[1] = 50
local transposed_shape = transposed:shape()
transposed_shape[1] = 50
array_equals(transposed:shape(), { 3, 2 })
array_equals(transposed:strides(), { 1, 3 })
assert(transposed:get(3, 2) == 6)
assert(matrix:version() == 0 and transposed:version() == 0)
assert(transposed:set_(42, 3, 2) == transposed)
assert(matrix:get(2, 3) == 42 and matrix:version() == 1 and transposed:version() == 1)

local column = matrix:select(2, 2)
array_equals(column:shape(), { 2 })
array_equals(column:strides(), { 3 })
assert(column:get(1) == 2 and column:get(2) == 5 and column:numel() == 2)
column:set_(-7, 2)
assert(transposed:get(2, 2) == -7 and matrix:version() == 2 and column:version() == 2)
assert(transposed:select(1, 2):get(2) == -7)

local scalar = column:select(1, 1)
array_equals(scalar:shape(), {})
scalar:set_(8)
assert(scalar:get() == 8 and scalar:numel() == 1 and matrix:get(1, 2) == 8)
assert(sm.tensor({ 1 / 3 }, {}):get() == 0.3333333432674408)
assert(sm.tensor({ 1 }):version() == 0)

local empty = sm.tensor({}, { 2, 0, 3 }):transpose(1, 3):select(3, 2)
array_equals(empty:shape(), { 3, 0 })
assert(empty:numel() == 0)
fails("index out of range", function() empty:get(1, 1) end)

local version = matrix:version()
fails("index out of range", function() transposed:set_(99, 0, 1) end)
fails("index out of range", function() matrix:get(1, 2.5) end)
fails("one index per dimension", function() matrix:get(1) end)
fails("value must be a number", function() matrix:set_("99", 1, 1) end)
fails("dimension out of range", function() matrix:transpose(1, 3) end)
assert(matrix:version() == version and matrix:get(1, 1) == 1)

fails("dense numeric array", function() sm.tensor({ [1] = 1, [3] = 3 }) end)
fails("dense numeric array", function() sm.tensor({ 1, "2" }) end)
fails("value count does not match shape", function() sm.tensor({ 1 }, { 2 }) end)
fails("non-negative integers", function() sm.tensor({}, { -1 }) end)
fails("exact integer range", function() sm.tensor({}, { 2^27, 2^27 }) end)
fails("dtype 'float32'", function() sm.tensor({ 1 }, nil, { dtype = "unsupported" }) end)
if require("ffi").os ~= "Linux" then
    fails("CUDA requires a Linux host", function() sm.tensor({ 1 }, nil, { device = "cuda" }) end)
end

local surviving_view = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }):transpose(1, 2):select(1, 2)
collectgarbage("collect")
collectgarbage("collect")
assert(surviving_view:get(2) == 4)
surviving_view:set_(20, 2)
assert(surviving_view:get(2) == 20 and surviving_view:version() == 1)

print("PASS float32 tensors, shared storage, offsets, versioning, and view lifetime")
