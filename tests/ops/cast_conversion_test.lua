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

if device == "cuda" then
    local ffi = require("ffi")
    local tensor_core = require("snowmoon.core.tensor")
    local function compare_bits(source, target, patterns, input_type, output_type)
        local count = 1024 * 1024 + 3
        local packed = tensor_core.empty({ count }, "cpu", source)
        local spaced = tensor_core.empty({ count * 2 }, "cpu", source)
        local input = ffi.cast(input_type, tensor_core.state(packed).buffer.data)
        local reference = ffi.cast(input_type, tensor_core.state(spaced).buffer.data)
        for i = 1, count do
            local pattern = patterns[(i - 1) % #patterns + 1]
            input[i - 1], reference[2 * (i - 1)] = pattern, pattern
        end
        local actual = packed:to("cuda"):cast(target):to("cpu")
        local expected = spaced:to("cuda"):slice(1, 1, 2 * count - 1, 2):cast(target):to("cpu")
        local a = ffi.cast(output_type, tensor_core.state(actual).buffer.data)
        local b = ffi.cast(output_type, tensor_core.state(expected).buffer.data)
        for i = 0, count - 1 do assert(a[i] == b[i], "vectorized cast changed the output bits") end
    end
    compare_bits("float32", "bfloat16", { 0x80000000, 0x7f800001, 0xff800000, 0x3f808000,
        0x3f818000, 0x00010000, 0x7f7fffff }, "uint32_t*", "uint16_t*")
    compare_bits("bfloat16", "float32", { 0x8000, 0x7f81, 0xff81, 0x7f80, 0x0001, 0x3f80, 0xff80 },
        "uint16_t*", "uint32_t*")

    local compiler = require("snowmoon.backend.cuda.compiler")
    local function transpose_cast(source, target, kernel)
        local input = sm.rand({ 1, 8, 1024, 128 }, sm.random.key(42), { device = device }):cast(source):transpose(2, 3)
        local expected = input:contiguous():cast(target)
        local enqueue, dispatched = compiler.enqueue, false
        compiler.enqueue = function(name, count, args, ...)
            if name == kernel and args[0].rank == 4 then dispatched = true end
            return enqueue(name, count, args, ...)
        end
        local ok, actual = pcall(input.cast, input, target)
        compiler.enqueue = enqueue
        assert(ok, actual)
        assert(dispatched and actual:cast("float32"):eq(expected:cast("float32")):all():get(),
            "strided vectorized cast changed the output")
    end
    transpose_cast("float32", "bfloat16", "sm_copy_float32_to_bfloat16_strided")
    transpose_cast("bfloat16", "float32", "sm_copy_bfloat16_to_float32_strided")
end

print("PASS " .. device .. " integer and floating casts, truncation, range checks, gradients, and JIT")
