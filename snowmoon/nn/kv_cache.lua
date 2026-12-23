-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local indexed = require("snowmoon.ops.primitives.indexed")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local cache = {}
local methods = {}
local states = setmetatable({}, { __mode = "k" })
local metatable = { __index = methods, __metatable = "Snowmoon KV cache" }
local fields = { batch = true, heads = true, capacity = true, key_depth = true, value_depth = true,
    device = true, dtype = true }

local function size(value, name)
    assert(type(value) == "number" and value > 0 and value < 2^53 and value % 1 == 0,
        "KV cache " .. name .. " must be a positive integer")
    return value
end

local function state(value)
    return assert(states[value], "expected a KVCache")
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
    local target = device.normalize(options.device)
    local format = options.dtype == nil and "float32" or options.dtype
    assert(format == "float32" or format == "bfloat16", "KV cache dtype must be float32 or bfloat16")
    local result = setmetatable({}, metatable)
    states[result] = { length = 0, capacity = capacity,
        key = tensor.empty({ batch, heads, capacity, key_depth }, target, format),
        value = tensor.empty({ batch, heads, capacity, value_depth }, target, format) }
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

function methods:truncate(length)
    capture.require_eager("truncating a KV cache")
    replay.reject("truncating a KV cache")
    local current = state(self)
    assert(type(length) == "number" and length % 1 == 0 and length >= 0 and length <= current.length,
        "KV cache truncation length must be within the populated prefix")
    current.length = length
    return self
end

function methods:reset()
    return methods.truncate(self, 0)
end

function methods:reorder(sources)
    capture.require_eager("reordering a KV cache")
    replay.reject("reordering a KV cache")
    local current = state(self)
    local key_state = tensor.state(current.key)
    local batch, heads, capacity, depth = key_state.shape[1], key_state.shape[2],
        key_state.shape[3], key_state.shape[4]
    local ids
    local source_state = tensor.state(sources)
    if source_state ~= nil then
        assert(#source_state.shape == 1 and source_state.shape[1] == batch,
            "KV cache reorder expects one source index per batch row")
        assert(source_state.buffer.dtype == "int32" or source_state.buffer.dtype == "int64",
            "KV cache reorder sources must be integer indices")
        ids = sources
        if ids:device() ~= current.key:device() then ids = ids:to(current.key:device()) end
        if ids:dtype() ~= "int64" then ids = ids:cast("int64") end
    else
        assert(type(sources) == "table" and #sources == batch,
            "KV cache reorder expects one source index per batch row")
        local count = 0
        for key, value in pairs(sources) do
            assert(type(key) == "number" and key >= 1 and key <= batch and key % 1 == 0,
                "KV cache reorder sources must be a dense array")
            assert(type(value) == "number" and value >= 1 and value <= batch and value % 1 == 0,
                "KV cache reorder source index is out of range")
            count = count + 1
        end
        assert(count == batch, "KV cache reorder sources must be a dense array")
        ids = tensor.new_indices(sources, { batch }, { dtype = "int64", device = current.key:device() })
    end
    local indices = ids:reshape({ batch, 1, 1, 1 }):expand({ batch, heads, capacity, depth })
    current.key = indexed.gather(current.key, 1, indices)
    local value_state = tensor.state(current.value)
    local value_depth = value_state.shape[4]
    local value_indices = ids:reshape({ batch, 1, 1, 1 }):expand({ batch, heads, capacity, value_depth })
    current.value = indexed.gather(current.value, 1, value_indices)
    return self
end

local function chunk(current, field, value)
    local input, target = tensor.state(value), tensor.state(current[field])
    assert(input and #input.shape == 4 and input.shape[3] > 0 and input.shape[1] == target.shape[1]
        and input.shape[2] == target.shape[2] and input.shape[4] == target.shape[4],
        "KV cache " .. field .. " shape must match [batch, heads, time, depth]")
    assert(input.buffer.device == target.buffer.device and input.buffer.dtype == target.buffer.dtype,
        "KV cache " .. field .. " must match cache device and dtype")
    return input.shape[3]
end

function cache.with_append(object, key, value, operation)
    capture.require_eager("writing a KV cache")
    replay.reject("writing a KV cache")
    assert(not tape.recording(), "KV cache attention requires sm.no_grad")
    local current = state(object)
    local time = chunk(current, "key", key)
    assert(time == chunk(current, "value", value), "KV cache key and value chunks must have the same length")
    local offset = current.length
    local total = offset + time
    assert(total <= current.capacity, "KV cache capacity exceeded")
    current.key:slice(3, offset + 1, total):copy_(key)
    current.value:slice(3, offset + 1, total):copy_(value)
    local output = operation(current.key:slice(3, 1, total), current.value:slice(3, 1, total), offset)
    current.length = total
    return output
end

return cache
