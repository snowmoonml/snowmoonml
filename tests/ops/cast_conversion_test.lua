-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA cast tests") end

local fixture = require("tests.fixtures.integer_casts")

local function tensor(values, shape, dtype, tracked)
    return sm.tensor(values, shape, { device = device, dtype = dtype, requires_grad = tracked })
end

for _, case in ipairs(fixture.cases) do
    local input = tensor(case.input, case.input_shape, case.source_dtype)
    local casted = input:cast(case.target_dtype)
    assert(casted:dtype() == case.target_dtype and casted:device() == device)
    check.tensor(casted:to("cpu"), case.expected_shape, case.expected)
end

local float32 = tensor({ 1.9, -1.9, 0, 2.25 }, { 2, 2 }, "float32")
local int32 = float32:cast("int32")
check.tensor(int32, { 2, 2 }, { 1, -1, 0, 2 })
local int64 = int32:cast("int64")
assert(int64:dtype() == "int64" and int64:get(1, 1) == 1LL and int64:get(2, 1) == 0LL)
check.tensor(int64:cast("float64"), { 2, 2 }, { 1, -1, 0, 2 })

local tracked = tensor({ 1.5, -2.5, 3.5 }, { 3 }, "float32", true)
local stopped = tracked:cast("int32")
assert(not stopped:requires_grad())
check.tensor(stopped:cast("float32"), { 3 }, { 1, -2, 3 })
local detached_input = tensor({ 1.5, -2.5, 3.5 }, { 3 }, "float32", true)
local through_float = detached_input:cast("int32"):cast("float32")
assert(not through_float:requires_grad())
local direct_float = detached_input:cast("float64")
assert(direct_float:requires_grad())
direct_float:sum():backward()
check.tensor(detached_input.grad, { 3 }, { 1, 1, 1 })

check.fails("cast value out of range for int32", function()
    tensor({ 2147483648.0 }, { 1 }, "float64"):cast("int32")
end)
check.fails("cast value out of range for int32", function()
    tensor({ -2147483649.0 }, { 1 }, "float64"):cast("int32")
end)
check.fails("cast value out of range for int32", function()
    sm.indices({ 2147483648LL }, { 1 }, { device = device, dtype = "int64" }):cast("int32")
end)
check.fails("cast value out of range for int64", function()
    tensor({ 2^63 }, { 1 }, "float64"):cast("int64")
end)
check.fails("cast value out of range for int32", function()
    tensor({ 0 / 0 }, { 1 }, "float64"):cast("int32")
end)
check.fails("cast value out of range for int64", function()
    tensor({ math.huge }, { 1 }, "float64"):cast("int64")
end)

local jit_cast = sm.jit(function(value) return value:cast("int32") end)
local replayed = jit_cast(tensor({ 1.9, -1.9, 2.5 }, { 3 }, "float32"))
assert(replayed:dtype() == "int32")
check.tensor(replayed:to("cpu"), { 3 }, { 1, -1, 2 })
local jit_wide = sm.jit(function(value) return value:cast("int64") end)
local replayed_wide = jit_wide(tensor({ 1, 2, 3 }, { 3 }, "int32"))
assert(replayed_wide:dtype() == "int64")
check.tensor(replayed_wide:to("cpu"), { 3 }, { 1, 2, 3 })

print("PASS " .. device .. " integer and floating casts, truncation, range checks, gradients, and JIT")
