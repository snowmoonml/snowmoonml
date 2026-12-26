-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local v = sm.tensor({ 0.5, -1, 2, 4 }, { 2, 2 }, options):transpose(1, 2):requires_grad_()
local x = sm.tensor({ 1, 2, -3 }, nil, options)
local indices = sm.indices({ 3, 1, 2 }, nil, options)
local function selected(input, gather_ids)
    local picked = sm.gather(input, 1, gather_ids)
    return picked * picked
end

assert(sm.profile == sm.testing.profile and sm.profile_cuda == sm.testing.profile_cuda)
assert(sm.testing.gradcheck(function(value) return value * value end, { v }))
assert(sm.testing.gradcheck(selected, { x, indices }))
assert(sm.testing.gradcheck(function(left, right) return left * right end, { x, x:clone() }, { argnums = { 2 } }))
assert(sm.testing.gradcheck(function(value) return value * value end, { sm.zeros({ 2, 0 }, options) }))
assert(v:version() == 0 and v.grad == nil and v:requires_grad())
check.fails("overlapping", function()
    sm.testing.gradcheck(function(value) return value end, { x:slice(1, 1, 1):expand({ 4 }) })
end)
check.fails("share storage", function() sm.testing.gradcheck(function(a, b) return a * b end, { x, x:detach() }) end)
check.fails("modified input 1", function()
    sm.testing.gradcheck(function(value)
        sm.no_grad(value.add_, value, 1)
        return value * 2
    end, { x })
end)
assert(x:get(1) == 1 and x:version() == 0)

-- The all-ones pullback agrees for this wrong rule. Individual output seeds expose it.
local swapped = sm.custom_gradient(function(input) return input * 1 end, function(_, g)
    return sm.gather(g, 1, indices)
end)
check.fails("input 1 element 1, output element 1", function() sm.testing.gradcheck(swapped, { x }) end)
local bad_zero = sm.custom_gradient(function(input) return input * 1 end, function(_, g) return g + 1 end)
check.fails("zero cotangent", function() sm.testing.gradcheck(bad_zero, { x }) end)
local wrong_shape = sm.register_op("test::wrong_gradient_shape", {
    forward = { [device] = function(_, input) return input * 2 end },
    backward = function(_, g) return g:sum() end,
})
check.fails("must match the input shape", function() sm.testing.opcheck(wrong_shape, { x }) end)
local wrong_alias = sm.register_op("test::wrong_output_alias", {
    forward = { [device] = function(_, input) return input:detach() end },
})
check.fails("undeclared input alias", function() sm.testing.opcheck(wrong_alias, { x }) end)
do
    local profile_input = sm.tensor({ 0.5, -1, 2, 4 }, { 2, 2 }, options)
    local report, profiled = sm.testing.profile(function()
        local first = profile_input * profile_input
        return first * profile_input
    end)
    assert(report.total_calls > 0 and report.total_cpu_ms >= 0)
    assert(report.total_allocations > 0 and report.total_allocated_bytes > 0)
    assert(report.lua_heap_kb_before >= 0 and report.lua_heap_kb_after >= 0
        and report.lua_heap_kb_delta == report.lua_heap_kb_after - report.lua_heap_kb_before)
    assert(report.tensor_allocated_bytes_before >= 0 and report.tensor_allocated_bytes_after >= 0
        and report.tensor_allocated_bytes_delta
            == report.tensor_allocated_bytes_after - report.tensor_allocated_bytes_before
        and report.tensor_peak_allocated_bytes_after >= report.tensor_peak_allocated_bytes_before
        and report.tensor_allocations_after >= report.tensor_allocations_before)
    assert((profiled - profile_input * profile_input * profile_input):abs():max():get() == 0)
    local names = {}
    for _, operation in ipairs(report.operations) do
        names[operation.name] = true
        assert(operation.calls > 0 and operation.inclusive_ms >= operation.exclusive_ms and operation.exclusive_ms >= 0)
        assert(operation.allocations >= 0 and operation.allocated_bytes >= 0)
    end
    assert(names.mul, "profile should report the mul operator")
    check.fails("nested profiling", function()
        sm.testing.profile(function()
            sm.testing.profile(function() return profile_input end)
        end)
    end)
    check.fails("profile boom", function()
        sm.testing.profile(function() error("profile boom") end)
    end)
    local after_error = sm.testing.profile(function() return profile_input * 2 end)
    assert(after_error.total_calls > 0)
    local top_report, top_value = sm.profile(function() return profile_input * 3 end)
    assert(top_report.total_calls > 0 and top_value:numel() == 4)
end
if device == "cuda" then
    local left = sm.tensor({ 0.2, -0.4, 0.7, 0.1 }, { 2, 2 }, options)
    local right = sm.tensor({ 0.3, 0.5, -0.2, 0.8 }, { 2, 2 }, options)
    local report_cuda, product = sm.testing.profile_cuda(function()
        return (left * right + left):sum()
    end)
    assert(product:numel() == 1)
    assert(report_cuda.total_calls > 0 and report_cuda.total_cpu_ms >= 0 and report_cuda.total_gpu_ms >= 0)
    assert(report_cuda.total_allocations > 0 and report_cuda.total_allocated_bytes > 0)
    assert(report_cuda.lua_heap_kb_before >= 0 and report_cuda.lua_heap_kb_after >= 0)
    assert(report_cuda.tensor_allocated_bytes_before >= 0 and report_cuda.tensor_allocated_bytes_after >= 0
        and report_cuda.tensor_allocated_bytes_delta
            == report_cuda.tensor_allocated_bytes_after - report_cuda.tensor_allocated_bytes_before
        and report_cuda.tensor_peak_allocated_bytes_after >= report_cuda.tensor_peak_allocated_bytes_before
        and report_cuda.tensor_allocations_after >= report_cuda.tensor_allocations_before)
    assert(type(report_cuda.memory_before) == "table" and type(report_cuda.memory_after) == "table")
    for _, snapshot in ipairs({ report_cuda.memory_before, report_cuda.memory_after }) do
        assert(snapshot.allocated_bytes >= 0 and snapshot.reserved_bytes >= snapshot.allocated_bytes
            and snapshot.peak_allocated_bytes >= snapshot.allocated_bytes
            and snapshot.peak_reserved_bytes >= snapshot.reserved_bytes)
    end
    local names_cuda = {}
    for _, operation in ipairs(report_cuda.operations) do
        names_cuda[operation.name] = true
        assert(operation.calls > 0 and operation.gpu_inclusive_ms >= operation.gpu_exclusive_ms
            and operation.gpu_exclusive_ms >= 0)
        assert(operation.allocations >= 0 and operation.allocated_bytes >= 0)
    end
    assert(names_cuda.mul and names_cuda.add and names_cuda.sum)
    local view_report = sm.testing.profile_cuda(function()
        local flat = left:reshape({ 4 })
        return flat * 2
    end)
    local saw_reshape = false
    for _, operation in ipairs(view_report.operations) do
        if operation.name == "reshape" then
            saw_reshape = true
            assert(operation.calls > 0 and operation.gpu_inclusive_ms == 0 and operation.gpu_exclusive_ms == 0
                and operation.allocations == 0 and operation.allocated_bytes == 0)
        end
    end
    assert(saw_reshape, "CUDA profile should report zero-time view operations")
    local top_cuda_report, top_cuda_value = sm.profile_cuda(function() return left * 3 end)
    assert(top_cuda_report.total_calls > 0 and top_cuda_value:numel() == 4)
    check.fails("nested profiling", function()
        sm.testing.profile_cuda(function()
            sm.testing.profile(function() return left * 2 end)
        end)
    end)
end
print("PASS " .. device .. " public gradient, custom operator, and profiling checks, diagnostics, and input isolation")
