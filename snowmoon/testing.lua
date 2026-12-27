-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local json = require("snowmoon.core.json")
local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local custom = require("snowmoon.autograd.custom_gradient")
local contracts = require("snowmoon.autograd.custom_operator").contracts
local cuda_device = require("snowmoon.backend.cuda.device")
local cuda_stream = require("snowmoon.backend.cuda.stream")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local storage = require("snowmoon.core.storage")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local testing = {}

local function options_for(options, allowed)
    if options == nil then return {} end
    assert(type(options) == "table", "expected testing options")
    for key in pairs(options) do assert(allowed[key], "unknown testing option: " .. tostring(key)) end
    return options
end

local function setup(operation, inputs, label)
    capture.require_eager(label)
    replay.reject(label)
    assert(type(operation) == "function", label .. " expects a function")
    layout.dense_length(inputs, label .. " inputs", function(value)
        return tensor.state(value) ~= nil or custom.is_scalar(value)
    end)
end

local function copy_inputs(inputs)
    local buffers, copies, copied = {}, {}, {}
    for _, value in ipairs(inputs) do
        local state = tensor.state(value)
        if state and state.count > 0 then
            local buffer = state.buffer
            local last = state.offset + layout.offset(state.count - 1, state.shape, state.strides, 0)
            local span = buffers[buffer]
            if span then
                span.first, span.last = math.min(span.first, state.offset), math.max(span.last, last)
            else
                buffers[buffer] = { first = state.offset, last = last }
            end
        end
    end
    for index, value in ipairs(inputs) do
        local state = tensor.state(value)
        if not state then
            copies[index] = value
        elseif copied[value] then
            copies[index] = copied[value]
        else
            local buffer = state.buffer
            local span = buffers[buffer] or { first = 0, last = -1 }
            buffers[buffer] = span
            if not span.copy then
                local count = span.last - span.first + 1
                span.copy = tensor.state(tensor.empty({ count }, buffer.device, buffer.dtype))
                if count > 0 then
                    memory.copy(span.copy.buffer.data, buffer.device, buffer.data + span.first,
                        buffer.device, count * dtype.resolve(buffer.dtype).bytes, buffer)
                end
            end
            local offset = state.count == 0 and 0 or state.offset - span.first
            local copy = tensor.alias(span.copy, state.shape, state.strides, offset, state.count)
            copied[value], copies[index] = copy, copy
        end
    end
    return copies
end

local function bytes(value)
    local state = tensor.state(value)
    if state.count == 0 then return "" end
    local host = tensor.state(value:to("cpu"))
    return ffi.string(host.buffer.data, host.count * dtype.resolve(host.buffer.dtype).bytes)
end

local function supports_gradcheck(state)
    return state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64")
end

local function selected_inputs(inputs, argnums)
    local selected, owners = {}, {}
    for _, value in ipairs(inputs) do
        local state = tensor.state(value)
        if state then owners[state.buffer] = (owners[state.buffer] or 0) + 1 end
    end
    if argnums == nil then
        argnums = {}
        for index, value in ipairs(inputs) do
            local state = tensor.state(value)
            if supports_gradcheck(state) then argnums[#argnums + 1] = index end
        end
    end
    assert(layout.dense_length(argnums, "gradcheck argnums") > 0, "gradcheck needs at least one float32 or float64 input")
    for _, index in ipairs(argnums) do
        layout.index(index, #inputs, "gradcheck argnums position")
        assert(not selected[index], "gradcheck argnums must be unique")
        selected[index] = true
        local state = tensor.state(inputs[index])
        assert(supports_gradcheck(state), "gradcheck selected inputs must be float32 or float64 tensors")
        assert(owners[state.buffer] == 1, "gradcheck selected inputs must not share storage with other arguments")
        local offsets = {}
        for i = 0, state.count - 1 do
            local offset = layout.offset(i, state.shape, state.strides, 0)
            assert(not offsets[offset], "gradcheck selected input has overlapping storage")
            offsets[offset] = true
        end
    end
    return argnums
end

local function checked_forward(fn, inputs)
    local versions = {}
    for i, value in ipairs(inputs) do
        if tensor.state(value) then versions[i] = value:version() end
    end
    local outputs = custom.pack(fn(unpack(inputs)))
    for i, version in pairs(versions) do
        assert(inputs[i]:version() == version, "gradcheck function modified input " .. i)
    end
    local result = tensor.state(outputs[1])
    assert(outputs.count == 1 and supports_gradcheck(result), "gradcheck expects one float32 or float64 tensor result")
    return outputs[1]
end

local function coordinates(shape, index)
    local result = {}
    for axis = #shape, 1, -1 do
        result[axis] = index % shape[axis] + 1
        index = math.floor(index / shape[axis])
    end
    return result
end

local function same_metadata(a, b)
    return a:dtype() == b:dtype() and a:device() == b:device() and layout.same_shape(a:shape(), b:shape())
end

local function finite(value)
    return type(value) == "number" and math.abs(value) < math.huge
end

local function close(actual, expected, atol, rtol)
    return finite(actual) and finite(expected)
        and math.abs(actual - expected) <= atol + rtol * math.abs(expected)
end

local function numerical(fn, args, value, index, output, eps)
    local axes = coordinates(value:shape(), index - 1)
    local original = value:get(unpack(axes))
    assert(finite(original), "gradcheck inputs must be finite")
    local step = eps * math.max(1, math.abs(original))
    value:set_(original + step, unpack(axes))
    local high = value:get(unpack(axes))
    local plus = checked_forward(fn, args)
    assert(same_metadata(output, plus), "gradcheck output metadata changed under perturbation")
    local upper = plus:to_table({ flat = true })
    value:set_(original - step, unpack(axes))
    local low = value:get(unpack(axes))
    assert(finite(high) and finite(low) and high > low, "gradcheck perturbation is not representable in " .. value:dtype())
    local minus = checked_forward(fn, args)
    assert(same_metadata(output, minus), "gradcheck output metadata changed under perturbation")
    local lower = minus:to_table({ flat = true })
    value:set_(original, unpack(axes))
    for row, entry in ipairs(upper) do upper[row] = (entry - lower[row]) / (high - low) end
    return upper
end

function testing.gradcheck(fn, inputs, options)
    setup(fn, inputs, "gradcheck")
    options = options_for(options, { argnums = true, eps = true, atol = true, rtol = true })
    local eps = options.eps
    local atol, rtol = options.atol, options.rtol
    assert(eps == nil or (finite(eps) and eps > 0), "gradcheck eps must be positive and finite")
    assert((atol == nil or (finite(atol) and atol >= 0)) and (rtol == nil or (finite(rtol) and rtol >= 0)),
        "gradcheck tolerances must be finite and nonnegative")
    local argnums = selected_inputs(inputs, options.argnums)
    local graph, active, probes = {}, copy_inputs(inputs), copy_inputs(inputs)
    local output = tape.scope(graph, true, function()
        for _, index in ipairs(argnums) do tape.require_grad(active[index], true) end
        return checked_forward(fn, active)
    end)
    local use_double = output:dtype() == "float64"
    for _, index in ipairs(argnums) do use_double = use_double and inputs[index]:dtype() == "float64" end
    eps = eps or (use_double and 1e-5 or 0.002)
    atol = atol or (use_double and 1e-8 or 0.001)
    rtol = rtol or (use_double and 1e-6 or 0.003)
    return tape.scope(graph, false, function()
        local base = checked_forward(fn, probes)
        assert(same_metadata(output, base), "gradcheck output metadata differs with gradient recording")
        local actual_base, expected_base = output:to_table({ flat = true }), base:to_table({ flat = true })
        for i, value in ipairs(actual_base) do
            assert(close(value, expected_base[i], atol, rtol), "gradcheck forward differs with gradient recording at output " .. i)
        end
        local rows, shape = {}, output:shape()
        local seed = tensor.full_like(output, 0, dtype.gradient(output:dtype()))
        for row = 0, output:numel() do
            local axes
            if row > 0 then
                axes = coordinates(shape, row - 1)
                seed:set_(1, unpack(axes))
            end
            local gradients = backward.run(graph, output, seed)
            rows[row] = {}
            for _, index in ipairs(argnums) do
                local gradient = gradients[active[index]]
                local values = gradient and gradient:to_table({ flat = true }) or {}
                if row == 0 then
                    for _, value in ipairs(values) do
                        assert(close(value, 0, atol, 0), "gradcheck backward must return zero for a zero cotangent")
                    end
                end
                rows[row][index] = values
            end
            if axes then seed:set_(0, unpack(axes)) end
        end
        for _, index in ipairs(argnums) do
            local value = probes[index]
            for column = 1, value:numel() do
                local expected = numerical(fn, probes, value, column, base, eps)
                for row, numeric in ipairs(expected) do
                    local analytic = rows[row][index][column] or 0
                    assert(close(analytic, numeric, atol, rtol),
                        ("gradcheck input %d element %d, output element %d: analytic %.8g, numerical %.8g")
                            :format(index, column, row, analytic, numeric))
                end
            end
        end
        return true
    end)
end

local profiling_active = false

local function allocation_size(shape, dtype_name)
    local count = 1
    for _, extent in ipairs(shape) do count = count * extent end
    return count * dtype.resolve(dtype_name).bytes
end

local function observe_allocations(stack)
    local original_empty = tensor.empty
    local total_allocations, total_allocated_bytes = 0, 0
    tensor.empty = function(shape, device, dtype_name, strides)
        local bytes = allocation_size(shape, dtype_name)
        local entry = stack[#stack]
        if entry then
            entry.allocations = (entry.allocations or 0) + 1
            entry.allocated_bytes = (entry.allocated_bytes or 0) + bytes
        end
        total_allocations = total_allocations + 1
        total_allocated_bytes = total_allocated_bytes + bytes
        return original_empty(shape, device, dtype_name, strides)
    end
    return function()
        tensor.empty = original_empty
        return total_allocations, total_allocated_bytes
    end
end

function testing.profile(fn, ...)
    capture.require_eager("profiling")
    replay.reject("profiling")
    assert(type(fn) == "function", "profiling expects a function")
    assert(not profiling_active, "nested profiling is unavailable")
    local function pack(...) return { n = select("#", ...), ... } end
    local args = pack(...)
    local records, stack, events, profile_started = {}, {}, {}, 0
    local hook = {}
    function hook.enter(name)
        local entry = { name = name, started = os.clock(), depth = #stack + 1,
            children = 0, allocations = 0, allocated_bytes = 0 }
        stack[#stack + 1] = entry
        return entry
    end
    function hook.leave(entry)
        local finished = os.clock()
        assert(stack[#stack] == entry, "profiling stack mismatch")
        stack[#stack] = nil
        local elapsed = (finished - entry.started) * 1000
        events[#events + 1] = { name = entry.name,
            start_ms = math.max(0, (entry.started - profile_started) * 1000),
            duration_ms = elapsed, depth = entry.depth, allocations = entry.allocations,
            allocated_bytes = entry.allocated_bytes }
        local parent = stack[#stack]
        if parent then parent.children = parent.children + elapsed end
        local exclusive = math.max(0, elapsed - entry.children)
        local record = records[entry.name]
        if not record then
            record = { name = entry.name, calls = 0, inclusive_ms = 0, exclusive_ms = 0,
                max_inclusive_ms = 0, max_exclusive_ms = 0,
                allocations = 0, max_allocations = 0, allocated_bytes = 0, max_allocated_bytes = 0 }
            records[entry.name] = record
        end
        record.calls = record.calls + 1
        record.inclusive_ms = record.inclusive_ms + elapsed
        record.exclusive_ms = record.exclusive_ms + exclusive
        if elapsed > record.max_inclusive_ms then record.max_inclusive_ms = elapsed end
        if exclusive > record.max_exclusive_ms then record.max_exclusive_ms = exclusive end
        record.allocations = record.allocations + entry.allocations
        if entry.allocations > record.max_allocations then record.max_allocations = entry.allocations end
        record.allocated_bytes = record.allocated_bytes + entry.allocated_bytes
        if entry.allocated_bytes > record.max_allocated_bytes then
            record.max_allocated_bytes = entry.allocated_bytes
        end
    end
    profiling_active = true
    registry.observe_profile(hook)
    local finish_allocations = observe_allocations(stack)
    local lua_before = collectgarbage("count")
    local tensor_before = storage.cpu_stats()
    local started = os.clock()
    profile_started = started
    local ok, results = pcall(function() return pack(fn(unpack(args, 1, args.n))) end)
    local elapsed = (os.clock() - started) * 1000
    local lua_after = collectgarbage("count")
    local tensor_after = storage.cpu_stats()
    registry.observe_profile(nil)
    profiling_active = false
    local total_allocations, total_allocated_bytes = finish_allocations()
    if not ok then error(results, 0) end
    local operations, total_calls = {}, 0
    for _, record in pairs(records) do
        record.mean_inclusive_ms = record.calls > 0 and record.inclusive_ms / record.calls or 0
        record.mean_exclusive_ms = record.calls > 0 and record.exclusive_ms / record.calls or 0
        record.mean_allocations = record.calls > 0 and record.allocations / record.calls or 0
        record.mean_allocated_bytes = record.calls > 0 and record.allocated_bytes / record.calls or 0
        operations[#operations + 1] = record
        total_calls = total_calls + record.calls
    end
    table.sort(operations, function(left, right)
        if left.exclusive_ms == right.exclusive_ms then return left.name < right.name end
        return left.exclusive_ms > right.exclusive_ms
    end)
    table.sort(events, function(left, right)
        if left.start_ms ~= right.start_ms then return left.start_ms < right.start_ms end
        if left.duration_ms ~= right.duration_ms then return left.duration_ms > right.duration_ms end
        return left.name < right.name
    end)
    local report = { total_cpu_ms = elapsed, total_calls = total_calls, events = events,
        total_allocations = total_allocations, total_allocated_bytes = total_allocated_bytes,
        lua_heap_kb_before = lua_before, lua_heap_kb_after = lua_after,
        lua_heap_kb_delta = lua_after - lua_before,
        tensor_allocated_bytes_before = tensor_before.allocated_bytes,
        tensor_allocated_bytes_after = tensor_after.allocated_bytes,
        tensor_allocated_bytes_delta = tensor_after.allocated_bytes - tensor_before.allocated_bytes,
        tensor_peak_allocated_bytes_before = tensor_before.peak_allocated_bytes,
        tensor_peak_allocated_bytes_after = tensor_after.peak_allocated_bytes,
        tensor_allocations_before = tensor_before.allocations,
        tensor_allocations_after = tensor_after.allocations,
        operations = operations }
    return report, unpack(results, 1, results.n)
end

function testing.profile_cuda(fn, ...)
    capture.require_eager("CUDA profiling")
    replay.reject("CUDA profiling")
    assert(type(fn) == "function", "CUDA profiling expects a function")
    assert(not profiling_active, "nested profiling is unavailable")
    local function pack(...) return { n = select("#", ...), ... } end
    local args = pack(...)
    local events = {}
    local top_start = cuda_stream.event({ timing = true })
    local top_end = cuda_stream.event({ timing = true })
    events[#events + 1], events[#events + 2] = top_start, top_end
    top_start:record()
    local stack, entries, view_calls = {}, {}, {}
    local hook = {}
    function hook.enter(name, view)
        if view then
            local entry = { name = name, view = true, allocations = 0, allocated_bytes = 0 }
            stack[#stack + 1] = entry
            return entry
        end
        local parent
        for index = #stack, 1, -1 do
            if not stack[index].view then parent = stack[index] break end
        end
        local started = cuda_stream.event({ timing = true })
        started:record()
        events[#events + 1] = started
        local entry = { name = name, start_event = started, parent = parent,
            depth = #stack + 1, allocations = 0, allocated_bytes = 0 }
        stack[#stack + 1] = entry
        entries[#entries + 1] = entry
        return entry
    end
    function hook.leave(entry)
        assert(stack[#stack] == entry, "profiling stack mismatch")
        stack[#stack] = nil
        if entry.view then
            local view = view_calls[entry.name]
            if not view then
                view = { calls = 0, allocations = 0, allocated_bytes = 0 }
                view_calls[entry.name] = view
            end
            view.calls = view.calls + 1
            view.allocations = view.allocations + entry.allocations
            view.allocated_bytes = view.allocated_bytes + entry.allocated_bytes
            return
        end
        local finished = cuda_stream.event({ timing = true })
        finished:record()
        events[#events + 1] = finished
        entry.stop_event = finished
    end
    local function close_events()
        for _, event in ipairs(events) do pcall(function() event:close() end) end
    end
    profiling_active = true
    registry.observe_profile(hook)
    local finish_allocations = observe_allocations(stack)
    local memory_before = cuda_device.stats()
    local lua_before = collectgarbage("count")
    local tensor_before = storage.cpu_stats()
    local started = os.clock()
    local ok, results = pcall(function() return pack(fn(unpack(args, 1, args.n))) end)
    local cpu_elapsed = (os.clock() - started) * 1000
    local lua_after = collectgarbage("count")
    local tensor_after = storage.cpu_stats()
    registry.observe_profile(nil)
    profiling_active = false
    local total_allocations, total_allocated_bytes = finish_allocations()
    top_end:record()
    local synchronize_ok, synchronize_error = pcall(cuda_stream.synchronize)
    if not ok then
        close_events()
        error(results, 0)
    end
    if not synchronize_ok then
        close_events()
        error(synchronize_error, 0)
    end
    local memory_after = cuda_device.stats()
    local total_gpu_ms = top_start:elapsed_time(top_end)
    for _, entry in ipairs(entries) do
        if entry.stop_event then
            entry.elapsed = entry.start_event:elapsed_time(entry.stop_event)
            if entry.parent then entry.parent.children = (entry.parent.children or 0) + entry.elapsed end
        end
    end
    local records, total_calls, trace_events = {}, 0, {}
    for _, entry in ipairs(entries) do
        if entry.elapsed then
            trace_events[#trace_events + 1] = { name = entry.name,
                start_ms = math.max(0, top_start:elapsed_time(entry.start_event)),
                duration_ms = math.max(0, entry.elapsed), depth = entry.depth,
                allocations = entry.allocations, allocated_bytes = entry.allocated_bytes }
            local exclusive = math.max(0, entry.elapsed - (entry.children or 0))
            local record = records[entry.name]
            if not record then
                record = { name = entry.name, calls = 0, gpu_inclusive_ms = 0, gpu_exclusive_ms = 0,
                    gpu_max_inclusive_ms = 0, gpu_max_exclusive_ms = 0,
                    allocations = 0, max_allocations = 0, allocated_bytes = 0, max_allocated_bytes = 0 }
                records[entry.name] = record
            end
            record.calls = record.calls + 1
            record.gpu_inclusive_ms = record.gpu_inclusive_ms + entry.elapsed
            record.gpu_exclusive_ms = record.gpu_exclusive_ms + exclusive
            if entry.elapsed > record.gpu_max_inclusive_ms then
                record.gpu_max_inclusive_ms = entry.elapsed
            end
            if exclusive > record.gpu_max_exclusive_ms then record.gpu_max_exclusive_ms = exclusive end
            record.allocations = record.allocations + entry.allocations
            if entry.allocations > record.max_allocations then record.max_allocations = entry.allocations end
            record.allocated_bytes = record.allocated_bytes + entry.allocated_bytes
            if entry.allocated_bytes > record.max_allocated_bytes then
                record.max_allocated_bytes = entry.allocated_bytes
            end
            total_calls = total_calls + 1
        end
    end
    for name, view in pairs(view_calls) do
        if not records[name] then
            records[name] = { name = name, calls = 0, gpu_inclusive_ms = 0, gpu_exclusive_ms = 0,
                gpu_max_inclusive_ms = 0, gpu_max_exclusive_ms = 0,
                allocations = 0, max_allocations = 0, allocated_bytes = 0, max_allocated_bytes = 0 }
        end
        local record = records[name]
        record.calls = record.calls + view.calls
        record.allocations = record.allocations + view.allocations
        record.allocated_bytes = record.allocated_bytes + view.allocated_bytes
        if view.allocations > record.max_allocations then record.max_allocations = view.allocations end
        if view.allocated_bytes > record.max_allocated_bytes then
            record.max_allocated_bytes = view.allocated_bytes
        end
        total_calls = total_calls + view.calls
    end
    close_events()
    local operations = {}
    for _, record in pairs(records) do
        record.gpu_mean_inclusive_ms = record.calls > 0 and record.gpu_inclusive_ms / record.calls or 0
        record.gpu_mean_exclusive_ms = record.calls > 0 and record.gpu_exclusive_ms / record.calls or 0
        record.mean_allocations = record.calls > 0 and record.allocations / record.calls or 0
        record.mean_allocated_bytes = record.calls > 0 and record.allocated_bytes / record.calls or 0
        operations[#operations + 1] = record
    end
    table.sort(operations, function(left, right)
        if left.gpu_exclusive_ms == right.gpu_exclusive_ms then return left.name < right.name end
        return left.gpu_exclusive_ms > right.gpu_exclusive_ms
    end)
    table.sort(trace_events, function(left, right)
        if left.start_ms ~= right.start_ms then return left.start_ms < right.start_ms end
        if left.duration_ms ~= right.duration_ms then return left.duration_ms > right.duration_ms end
        return left.name < right.name
    end)
    local report = { total_cpu_ms = cpu_elapsed, total_gpu_ms = total_gpu_ms, events = trace_events,
        total_calls = total_calls, total_allocations = total_allocations,
        total_allocated_bytes = total_allocated_bytes,
        lua_heap_kb_before = lua_before, lua_heap_kb_after = lua_after,
        lua_heap_kb_delta = lua_after - lua_before,
        tensor_allocated_bytes_before = tensor_before.allocated_bytes,
        tensor_allocated_bytes_after = tensor_after.allocated_bytes,
        tensor_allocated_bytes_delta = tensor_after.allocated_bytes - tensor_before.allocated_bytes,
        tensor_peak_allocated_bytes_before = tensor_before.peak_allocated_bytes,
        tensor_peak_allocated_bytes_after = tensor_after.peak_allocated_bytes,
        tensor_allocations_before = tensor_before.allocations,
        tensor_allocations_after = tensor_after.allocations,
        memory_before = memory_before, memory_after = memory_after, operations = operations }
    return report, unpack(results, 1, results.n)
end

function testing.profile_trace(report, options)
    assert(type(report) == "table" and type(report.events) == "table",
        "profile_trace expects a profile report with events")
    if options == nil then options = {} end
    assert(type(options) == "table", "profile_trace options must be a table")
    for key in pairs(options) do
        assert(key == "memory", "unknown profile_trace option: " .. tostring(key))
    end
    local include_memory = options.memory
    if include_memory == nil then include_memory = true end
    assert(type(include_memory) == "boolean", "profile_trace memory must be a boolean")
    local trace_events = setmetatable({}, json.array)
    local latest_end = 0
    for index, event in ipairs(report.events) do
        assert(type(event) == "table" and type(event.name) == "string" and event.name ~= "",
            "profile_trace event " .. index .. " must have a nonempty name")
        local start_ms, duration_ms = event.start_ms, event.duration_ms
        assert(type(start_ms) == "number" and start_ms == start_ms and start_ms >= 0 and start_ms < math.huge,
            "profile_trace event " .. index .. " start_ms must be finite and non-negative")
        assert(type(duration_ms) == "number" and duration_ms == duration_ms
            and duration_ms >= 0 and duration_ms < math.huge,
            "profile_trace event " .. index .. " duration_ms must be finite and non-negative")
        local depth = event.depth == nil and 1 or event.depth
        assert(type(depth) == "number" and depth >= 1 and depth < 2^53 and depth % 1 == 0,
            "profile_trace event " .. index .. " depth must be a positive exact integer")
        local allocations = event.allocations == nil and 0 or event.allocations
        local allocated_bytes = event.allocated_bytes == nil and 0 or event.allocated_bytes
        assert(type(allocations) == "number" and allocations >= 0 and allocations < 2^53
            and allocations % 1 == 0,
            "profile_trace event " .. index .. " allocations must be a non-negative exact integer")
        assert(type(allocated_bytes) == "number" and allocated_bytes >= 0 and allocated_bytes < 2^53
            and allocated_bytes % 1 == 0,
            "profile_trace event " .. index .. " allocated_bytes must be a non-negative exact integer")
        local ts = start_ms * 1000
        local dur = duration_ms * 1000
        if ts + dur > latest_end then latest_end = ts + dur end
        trace_events[#trace_events + 1] = {
            name = event.name, cat = "snowmoon", ph = "X",
            ts = ts, dur = dur, pid = 1, tid = 1,
            args = { depth = depth, allocations = allocations, allocated_bytes = allocated_bytes },
        }
    end
    if include_memory then
        local function snapshot(suffix)
            local values = {}
            local lua_heap = report["lua_heap_kb_" .. suffix]
            if type(lua_heap) == "number" then values.lua_heap_kb = lua_heap end
            local allocated = report["tensor_allocated_bytes_" .. suffix]
            if type(allocated) == "number" then values.tensor_allocated_bytes = allocated end
            local peak = report["tensor_peak_allocated_bytes_" .. suffix]
            if type(peak) == "number" then values.tensor_peak_allocated_bytes = peak end
            local allocations = report["tensor_allocations_" .. suffix]
            if type(allocations) == "number" then values.tensor_allocations = allocations end
            local memory = report["memory_" .. suffix]
            if type(memory) == "table" then
                for _, field in ipairs({ "allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes" }) do
                    if type(memory[field]) == "number" then values["cuda_" .. field] = memory[field] end
                end
            end
            return values
        end
        local before, after = snapshot("before"), snapshot("after")
        if next(before) ~= nil or next(after) ~= nil then
            trace_events[#trace_events + 1] = {
                name = "snowmoon.memory", cat = "snowmoon", ph = "C",
                ts = 0, pid = 1, tid = 1, args = before,
            }
            trace_events[#trace_events + 1] = {
                name = "snowmoon.memory", cat = "snowmoon", ph = "C",
                ts = math.max(latest_end, type(report.total_cpu_ms) == "number" and report.total_cpu_ms * 1000 or 0),
                pid = 1, tid = 1, args = after,
            }
        end
    end
    return json.encode({ displayTimeUnit = "ms", traceEvents = trace_events })
end

function testing.opcheck(operation, inputs, options)
    setup(operation, inputs, "opcheck")
    local contract = assert(contracts[operation], "opcheck expects an operator returned by sm.register_op")
    options = options_for(options, { backward = true })
    assert(options.backward == nil or type(options.backward) == "boolean", "opcheck backward must be a boolean")
    local eager, training = copy_inputs(inputs), copy_inputs(inputs)
    local function forward(args)
        local saved = {}
        for index, value in ipairs(args) do
            if tensor.state(value) and not contract.mutates[index] then saved[index] = { value:version(), bytes(value) } end
        end
        local output = operation(unpack(args))
        for index, previous in pairs(saved) do
            assert(args[index]:version() == previous[1] and bytes(args[index]) == previous[2],
                contract.name .. " modified undeclared input " .. index)
        end
        return output
    end
    local output = tape.no_grad(forward, eager)
    if options.backward == false or (options.backward == nil and not contract.backward) then return true end
    local graph = {}
    return tape.scope(graph, true, function()
        local selected = false
        for _, value in ipairs(training) do
            local state = tensor.state(value)
            if state and dtype.is_floating(state.buffer.dtype) then
                tape.require_grad(value, true)
                selected = true
            end
        end
        assert(selected, "opcheck backward needs a floating-point tensor input")
        local tracked = forward(training)
        assert(tape.node(graph, tracked), contract.name .. " did not register a backward node")
        local seed = tensor.full_like(tracked, 1, "float32")
        return tape.no_grad(function()
            assert(same_metadata(output, tracked), contract.name .. " output metadata differs with gradient recording")
            backward.run(graph, tracked, seed)
            return true
        end)
    end)
end

function testing.allclose(actual, expected, options)
    if options == nil then options = {} end
    for key in pairs(options) do
        assert(key == "rtol" or key == "atol", "unknown allclose option: " .. tostring(key))
    end
    local rtol = options.rtol == nil and 1e-5 or options.rtol
    local atol = options.atol == nil and 1e-8 or options.atol
    assert(type(rtol) == "number" and rtol >= 0 and rtol < math.huge, "allclose rtol must be finite and non-negative")
    assert(type(atol) == "number" and atol >= 0 and atol < math.huge, "allclose atol must be finite and non-negative")
    local actual_state = assert(tensor.state(actual), "allclose expects two tensors")
    local expected_state = assert(tensor.state(expected), "allclose expects two tensors")
    if not layout.same_shape(actual_state.shape, expected_state.shape)
        or actual_state.count ~= expected_state.count then return false end
    local left = actual:to("cpu"):to_table({ flat = true })
    local right = expected:to("cpu"):to_table({ flat = true })
    for index = 1, math.max(#left, #right) do
        local a, b = left[index], right[index]
        if type(a) == "number" and type(b) == "number" then
            if a ~= a or b ~= b then
                if a == a or b == b then return false end
            elseif math.abs(a - b) > atol + rtol * math.abs(b) then
                return false
            end
        elseif a ~= b then
            return false
        end
    end
    return true
end

return testing
