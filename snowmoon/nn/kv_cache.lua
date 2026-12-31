-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local indexed = require("snowmoon.ops.primitives.indexed")
local joining = require("snowmoon.ops.primitives.concat")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local cache = {}
local methods = {}
local states = setmetatable({}, { __mode = "k" })
local metatable = { __index = methods, __metatable = "Snowmoon KV cache" }
local fields = { batch = true, heads = true, capacity = true, key_depth = true, value_depth = true,
    device = true, dtype = true, window_size = true, sink_tokens = true, preallocate = true }

local function size(value, name)
    assert(type(value) == "number" and value > 0 and value < 2^53 and value % 1 == 0,
        "KV cache " .. name .. " must be a positive integer")
    return value
end

local function count(value, name)
    assert(type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0,
        "KV cache " .. name .. " must be a non-negative exact integer")
    return value
end

local function state(value)
    return assert(states[value], "expected a KVCache")
end

local function ranges_for(length, window, sinks)
    if length <= 0 then return {} end
    local sink_count = math.min(sinks, length)
    local ranges = {}
    if sink_count > 0 then ranges[1] = { 1, sink_count } end
    if length > sink_count then
        local recent_start = math.max(sink_count + 1, length - window + 1)
        if #ranges > 0 and recent_start <= ranges[1][2] + 1 then
            ranges[1][2] = length
        else
            ranges[#ranges + 1] = { recent_start, length }
        end
    end
    return ranges
end

local function range_count(ranges)
    local total = 0
    for _, range in ipairs(ranges) do total = total + range[2] - range[1] + 1 end
    return total
end

local function range_covered(ranges, first, last)
    local position = first
    for _, range in ipairs(ranges) do
        if range[2] >= position then
            if range[1] > position then return false end
            position = math.min(last, range[2]) + 1
            if position > last then return true end
        end
    end
    return position > last
end

local function segments_for(ranges, source_offset, kind)
    local segments, index = {}, source_offset
    for _, range in ipairs(ranges) do
        segments[#segments + 1] = { first = range[1], last = range[2], index = index, kind = kind }
        index = index + range[2] - range[1] + 1
    end
    return segments
end

local function retained(source, ranges, segments)
    local parts = {}
    for _, range in ipairs(ranges) do
        for _, segment in ipairs(segments) do
            local first = math.max(range[1], segment.first)
            local last = math.min(range[2], segment.last)
            if first <= last then
                local start = segment.index + (first - segment.first)
                parts[#parts + 1] = source:slice(3, start, start + last - first)
            end
        end
    end
    assert(#parts > 0, "compact KV cache had no retained positions")
    if #parts == 1 then return parts[1]:clone() end
    return joining.concat(parts, 3)
end

function cache.new(options)
    capture.require_eager("creating a KV cache")
    replay.reject("creating a KV cache")
    assert(type(options) == "table", "expected KVCache options")
    for key in pairs(options) do assert(fields[key], "unknown KVCache option: " .. tostring(key)) end
    local batch, heads = size(options.batch, "batch"), size(options.heads, "heads")
    local capacity = size(options.capacity, "capacity")
    local key_depth = size(options.key_depth, "key_depth")
    local value_depth = options.value_depth == nil and key_depth or size(options.value_depth, "value_depth")
    local window, sinks = options.window_size, options.sink_tokens
    assert(window == nil or (type(window) == "number" and window >= 1 and window < 2^53
        and window % 1 == 0), "KV cache window_size must be a positive exact integer")
    assert(sinks == nil or (type(sinks) == "number" and sinks >= 0 and sinks < 2^53
        and sinks % 1 == 0), "KV cache sink_tokens must be a non-negative exact integer")
    assert(sinks == nil or window ~= nil, "KV cache sink_tokens requires window_size")
    assert(options.preallocate == nil or type(options.preallocate) == "boolean",
        "KV cache preallocate must be a boolean")
    assert(not options.preallocate or window == nil, "KV cache preallocate requires a dense cache")
    local target = device.normalize(options.device)
    local format = options.dtype == nil and "float32" or options.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "KV cache dtype must be float32, float64, or bfloat16")
    local result = setmetatable({}, metatable)
    local stored_capacity = window == nil and capacity or math.min(capacity, window + (sinks or 0))
    local current = { length = 0, capacity = capacity, stored = 0, stored_capacity = stored_capacity,
        window = window, sinks = sinks or 0, preallocate = options.preallocate }
    if window == nil then
        current.key = tensor.empty({ batch, heads, 0, key_depth }, target, format)
        current.value = tensor.empty({ batch, heads, 0, value_depth }, target, format)
    else
        current.key = tensor.empty({ batch, heads, 0, key_depth }, target, format)
        current.value = tensor.empty({ batch, heads, 0, value_depth }, target, format)
        current.empty_key, current.empty_value = current.key, current.value
    end
    states[result] = current
    return result
end

function methods:length()
    capture.require_eager("reading a KV cache length")
    replay.reject("reading a KV cache length")
    return state(self).length
end

function methods:capacity()
    return state(self).capacity
end

function methods:allocated_capacity()
    local current = state(self)
    return tensor.state(current.key).shape[3]
end

function methods:window_size()
    return state(self).window
end

function methods:sink_tokens()
    return state(self).sinks
end

function methods:retained_length()
    return state(self).stored
end

function methods:retained_capacity()
    return state(self).stored_capacity
end

function methods:truncate(length)
    capture.require_eager("truncating a KV cache")
    replay.reject("truncating a KV cache")
    local current = state(self)
    assert(type(length) == "number" and length % 1 == 0 and length >= 0 and length <= current.length,
        "KV cache truncation length must be within the populated prefix")
    if current.window == nil then
        current.length, current.stored = length, length
        return self
    end
    if length == current.length then return self end
    if length == 0 then
        current.key, current.value = current.empty_key, current.empty_value
        current.length, current.stored = 0, 0
        return self
    end
    local old_ranges = ranges_for(current.length, current.window, current.sinks)
    local target_ranges = ranges_for(length, current.window, current.sinks)
    for _, range in ipairs(target_ranges) do
        assert(range_covered(old_ranges, range[1], range[2]),
            "compact KV cache cannot truncate across evicted positions")
    end
    local segments = segments_for(old_ranges, 1, "old")
    local new_key = retained(current.key, target_ranges, segments)
    local new_value = retained(current.value, target_ranges, segments)
    current.key, current.value = new_key, new_value
    current.length, current.stored = length, range_count(target_ranges)
    return self
end

function methods:reset()
    return methods.truncate(self, 0)
end

local function reorder_rows(input, rows, stored)
    local shape = input:shape()
    local batch, heads, capacity, depth = unpack(shape)
    local live = stored == capacity and input or input:slice(3, 1, stored)
    local indices = rows:expand({ batch, heads, stored, depth })
    local gathered = indexed.gather(live, 1, indices)
    if stored == capacity then return gathered end
    local replacement = tensor.empty(shape, input:device(), input:dtype())
    if stored > 0 then replacement:slice(3, 1, stored):copy_(gathered) end
    return replacement
end

local function reorder_cpu(input, sources, stored)
    local shape = input:shape()
    local replacement = tensor.empty(shape, "cpu", input:dtype())
    for row, source in ipairs(sources) do
        local target, previous = replacement:select(1, row), input:select(1, source)
        if stored == shape[3] then
            target:copy_(previous)
        else
            for head = 1, shape[2] do
                target:select(1, head):slice(1, 1, stored):copy_(previous:select(1, head):slice(1, 1, stored))
            end
        end
    end
    return replacement
end

function methods:reorder(sources)
    capture.require_eager("reordering a KV cache")
    replay.reject("reordering a KV cache")
    local current = state(self)
    local batch = tensor.state(current.key).shape[1]
    local target = current.key:device()
    local ids, host
    local source_state = tensor.state(sources)
    if source_state ~= nil then
        assert(#source_state.shape == 1 and source_state.shape[1] == batch,
            "KV cache reorder expects one source index per batch row")
        assert(source_state.buffer.dtype == "int32" or source_state.buffer.dtype == "int64",
            "KV cache reorder sources must be integer indices")
        if target == "cpu" or source_state.buffer.device == "cpu" or current.stored == 0 then
            host = sources:to("cpu"):to_table({ flat = true })
            for row, index in ipairs(host) do host[row] = tonumber(index) end
        else
            ids = sources:to(target):contiguous()
        end
    else
        host = sources
    end
    local new_key, new_value
    if not ids then
        assert(type(host) == "table" and #host == batch,
            "KV cache reorder expects one source index per batch row")
        local count, unchanged = 0, true
        for key, value in pairs(host) do
            assert(type(key) == "number" and key >= 1 and key <= batch and key % 1 == 0,
                "KV cache reorder sources must be a dense array")
            assert(type(value) == "number" and value >= 1 and value <= batch and value % 1 == 0,
                "KV cache reorder source index is out of range")
            count = count + 1
            unchanged = unchanged and key == value
        end
        assert(count == batch, "KV cache reorder sources must be a dense array")
        if current.stored == 0 or unchanged then return self end
        if target == "cpu" then
            new_key = reorder_cpu(current.key, host, current.stored)
            new_value = reorder_cpu(current.value, host, current.stored)
        else
            ids = tensor.new_indices(host, { batch }, { dtype = "int64", device = target })
        end
    end
    if ids then
        local rows = ids:reshape({ batch, 1, 1, 1 })
        new_key = reorder_rows(current.key, rows, current.stored)
        new_value = reorder_rows(current.value, rows, current.stored)
    end
    current.key, current.value = new_key, new_value
    return self
end

local function chunk(current, field, value)
    local input, target = tensor.state(value), tensor.state(current[field])
    assert(input and #input.shape == 4 and input.shape[3] > 0 and input.shape[1] == target.shape[1]
        and input.shape[2] == target.shape[2] and input.shape[4] == target.shape[3 + 1],
        "KV cache " .. field .. " shape must match [batch, heads, time, depth]")
    assert(input.buffer.device == target.buffer.device and input.buffer.dtype == target.buffer.dtype,
        "KV cache " .. field .. " must match cache device and dtype")
    return input.shape[3]
end

local function dense_storage(current, target)
    local key_state, value_state = tensor.state(current.key), tensor.state(current.value)
    local physical = key_state.shape[3]
    if target <= physical then return current.key, current.value end
    local batch, heads, key_depth = key_state.shape[1], key_state.shape[2], key_state.shape[4]
    local value_depth = value_state.shape[4]
    local capacity = physical == 0 and target
        or math.min(current.capacity, math.max(target, physical * 2))
    if current.preallocate then capacity = current.capacity end
    local key = tensor.empty({ batch, heads, capacity, key_depth },
        key_state.buffer.device, key_state.buffer.dtype)
    local value = tensor.empty({ batch, heads, capacity, value_depth },
        value_state.buffer.device, value_state.buffer.dtype)
    if current.length > 0 then
        key:slice(3, 1, current.length):copy_(current.key:slice(3, 1, current.length))
        value:slice(3, 1, current.length):copy_(current.value:slice(3, 1, current.length))
    end
    return key, value
end

local function append_dense(current, key, value, time, operation)
    assert(key:shape()[3] == value:shape()[3], "KV cache key and value chunks must have the same length")
    local offset = current.length
    local total = offset + time
    assert(total <= current.capacity, "KV cache capacity exceeded")
    local keys, values = dense_storage(current, total)
    keys:slice(3, offset + 1, total):copy_(key)
    values:slice(3, offset + 1, total):copy_(value)
    local output = operation(keys:slice(3, 1, total), values:slice(3, 1, total), offset)
    current.key, current.value = keys, values
    current.length, current.stored = total, total
    return output
end

local function append_compact(current, key, value, time, operation)
    local old_length = current.length
    local total = old_length + time
    assert(total <= current.capacity, "KV cache capacity exceeded")
    local old_ranges = ranges_for(old_length, current.window, current.sinks)
    local old_count = current.stored
    assert(old_count == range_count(old_ranges), "compact KV cache stored-length mismatch")
    local new_ranges = ranges_for(total, current.window, current.sinks)
    local combined_key, combined_value = key, value
    if old_count > 0 then
        combined_key = joining.concat({ current.key, key }, 3)
        combined_value = joining.concat({ current.value, value }, 3)
    end
    local segments = segments_for(old_ranges, 1, "old")
    segments[#segments + 1] = { first = old_length + 1, last = total,
        index = old_count + 1, kind = "new" }
    local new_key = retained(combined_key, new_ranges, segments)
    local new_value = retained(combined_value, new_ranges, segments)
    local position_values = {}
    for _, range in ipairs(old_ranges) do
        for position = range[1], range[2] do position_values[#position_values + 1] = position end
    end
    for position = old_length + 1, total do position_values[#position_values + 1] = position end
    local positions = tensor.new_indices(position_values, { #position_values },
        { device = current.key:device(), dtype = "int64" })
    local output = operation(combined_key, combined_value, old_length, positions)
    current.key, current.value = new_key, new_value
    current.length, current.stored = total, range_count(new_ranges)
    return output
end

function cache.with_append(object, key, value, operation)
    capture.require_eager("writing a KV cache")
    replay.reject("writing a KV cache")
    assert(not tape.recording(), "KV cache attention requires sm.no_grad")
    local current = state(object)
    local time = chunk(current, "key", key)
    assert(time == chunk(current, "value", value), "KV cache key and value chunks must have the same length")
    if current.window == nil then return append_dense(current, key, value, time, operation) end
    return append_compact(current, key, value, time, operation)
end

return cache
