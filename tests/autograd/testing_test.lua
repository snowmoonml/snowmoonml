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

assert(sm.profile == sm.testing.profile and sm.profile_cuda == sm.testing.profile_cuda
    and sm.profile_trace == sm.testing.profile_trace)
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
        assert(math.abs(operation.mean_inclusive_ms - operation.inclusive_ms / operation.calls) <= 1e-12)
        assert(math.abs(operation.mean_exclusive_ms - operation.exclusive_ms / operation.calls) <= 1e-12)
        assert(operation.max_inclusive_ms >= operation.mean_inclusive_ms - 1e-12
            and operation.max_inclusive_ms <= operation.inclusive_ms + 1e-12)
        assert(operation.max_exclusive_ms >= operation.mean_exclusive_ms - 1e-12
            and operation.max_exclusive_ms <= operation.exclusive_ms + 1e-12)
        assert(math.abs(operation.mean_allocations - operation.allocations / operation.calls) <= 1e-12)
        assert(operation.max_allocations >= operation.mean_allocations - 1e-12
            and operation.max_allocations <= operation.allocations)
        assert(math.abs(operation.mean_allocated_bytes - operation.allocated_bytes / operation.calls) <= 1e-9)
        assert(operation.max_allocated_bytes >= operation.mean_allocated_bytes - 1e-9
            and operation.max_allocated_bytes <= operation.allocated_bytes)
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
    assert(type(report.events) == "table" and #report.events == report.total_calls)
    local trace = sm.testing.profile_trace(report)
    local decoded_trace = sm.json.decode(trace)
    assert(decoded_trace.displayTimeUnit == "ms" and type(decoded_trace.traceEvents) == "table")
    local complete_count, counter_count = 0, 0
    local saw_mul_trace = false
    local memory_events = {}
    for _, event in ipairs(decoded_trace.traceEvents) do
        assert(event.cat == "snowmoon" and event.pid == 1 and event.tid == 1)
        if event.ph == "X" then
            complete_count = complete_count + 1
            assert(type(event.ts) == "number" and event.ts >= 0 and type(event.dur) == "number" and event.dur >= 0)
            assert(type(event.args.allocations) == "number" and event.args.allocations >= 0
                and type(event.args.allocated_bytes) == "number" and event.args.allocated_bytes >= 0)
            if event.name == "mul" then saw_mul_trace = true end
        elseif event.ph == "C" then
            counter_count = counter_count + 1
            assert(event.name == "snowmoon.memory" and type(event.ts) == "number" and event.ts >= 0)
            memory_events[#memory_events + 1] = event
        end
    end
    assert(complete_count == #report.events)
    assert(counter_count == 2 and memory_events[1].args.lua_heap_kb == report.lua_heap_kb_before
        and memory_events[2].args.lua_heap_kb == report.lua_heap_kb_after
        and memory_events[2].args.tensor_allocated_bytes == report.tensor_allocated_bytes_after)
    local no_memory = sm.json.decode(sm.testing.profile_trace(report, { memory = false }))
    assert(#no_memory.traceEvents == #report.events)
    check.fails("unknown profile_trace option", function()
        sm.testing.profile_trace(report, { extra = true })
    end)
    check.fails("profile_trace memory must be a boolean", function()
        sm.testing.profile_trace(report, { memory = 1 })
    end)
    assert(saw_mul_trace, "profile trace should include mul events")
    local empty_report = { events = {} }
    local empty_trace = sm.json.decode(sm.testing.profile_trace(empty_report))
    assert(type(empty_trace.traceEvents) == "table" and #empty_trace.traceEvents == 0)
    check.fails("profile_trace expects a profile report with events", function()
        sm.testing.profile_trace({})
    end)
    check.fails("duration_ms must be finite and non-negative", function()
        sm.testing.profile_trace({ events = { { name = "mul", start_ms = 0, duration_ms = -1 } } })
    end)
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
        assert(math.abs(operation.gpu_mean_inclusive_ms - operation.gpu_inclusive_ms / operation.calls) <= 1e-9)
        assert(math.abs(operation.gpu_mean_exclusive_ms - operation.gpu_exclusive_ms / operation.calls) <= 1e-9)
        assert(operation.gpu_max_inclusive_ms >= operation.gpu_mean_inclusive_ms - 1e-9
            and operation.gpu_max_inclusive_ms <= operation.gpu_inclusive_ms + 1e-9)
        assert(operation.gpu_max_exclusive_ms >= operation.gpu_mean_exclusive_ms - 1e-9
            and operation.gpu_max_exclusive_ms <= operation.gpu_exclusive_ms + 1e-9)
        assert(math.abs(operation.mean_allocations - operation.allocations / operation.calls) <= 1e-12)
        assert(operation.max_allocations >= operation.mean_allocations - 1e-12
            and operation.max_allocations <= operation.allocations)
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
                and operation.gpu_mean_inclusive_ms == 0 and operation.gpu_mean_exclusive_ms == 0
                and operation.gpu_max_inclusive_ms == 0 and operation.gpu_max_exclusive_ms == 0
                and operation.allocations == 0 and operation.allocated_bytes == 0)
        end
    end
    assert(saw_reshape, "CUDA profile should report zero-time view operations")
    local top_cuda_report, top_cuda_value = sm.profile_cuda(function() return left * 3 end)
    assert(top_cuda_report.total_calls > 0 and top_cuda_value:numel() == 4)
    assert(type(report_cuda.events) == "table" and #report_cuda.events > 0)
    local cuda_trace = sm.json.decode(sm.profile_trace(report_cuda))
    local cuda_trace_names, cuda_counters = {}, 0
    for _, event in ipairs(cuda_trace.traceEvents) do
        if event.ph == "X" then
            assert(event.ts >= 0 and event.dur >= 0 and event.cat == "snowmoon")
            cuda_trace_names[event.name] = true
        elseif event.ph == "C" then
            cuda_counters = cuda_counters + 1
            assert(event.args.cuda_allocated_bytes ~= nil and event.args.lua_heap_kb ~= nil)
        end
    end
    assert(cuda_trace_names.mul and cuda_trace_names.add and cuda_trace_names.sum and cuda_counters == 2)
    check.fails("nested profiling", function()
        sm.testing.profile_cuda(function()
            sm.testing.profile(function() return left * 2 end)
        end)
    end)
end
print("PASS " .. device .. " public gradient, custom operator, and profiling checks, diagnostics, and input isolation")
