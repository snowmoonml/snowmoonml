-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local float32 = dtype.resolve("float32")
local fields = { causal = true }

local function read_id(source, index)
    local value = tonumber(source[index])
    assert(value ~= nil and value >= 0 and value < 2^53 and value % 1 == 0,
        "document_mask document_ids must contain non-negative exact integers")
    return value
end

local function fill(output, plan, source, offset)
    local batch, time, causal = plan.batch, plan.time, plan.causal
    local ids = {}
    for sample = 0, batch - 1 do
        local sample_base = offset + sample * time
        for position = 0, time - 1 do ids[position] = read_id(source, sample_base + position) end
        local sample_base_out = sample * time * time
        for query = 0, time - 1 do
            local query_id = ids[query]
            local row = sample_base_out + query * time
            if query_id == 0 then
                for key = 0, time - 1 do output[row + key] = 1 end
            else
                local last = causal and query or time - 1
                for key = 0, time - 1 do
                    local allowed = key <= last and ids[key] == query_id
                    output[row + key] = allowed and 0 or 1
                end
            end
        end
    end
end

local function host_pointer(state)
    if state.buffer.device == "cpu" then return state.buffer.data, state.offset end
    local format = dtype.resolve(state.buffer.dtype)
    local copy = memory.allocate(state.count, format, "cpu")
    memory.copy(copy, "cpu", state.buffer.data + state.offset, state.buffer.device,
        state.count * format.bytes, state)
    return copy, 0
end

registry.define{
    name = "attention_document_mask", arity = 1, parameters = 1, internal = true, integer = true,
    jvp = false,
    shape = function(inputs, causal)
        local ids = inputs[1]
        local rank = #ids.shape
        assert(rank == 1 or rank == 2, "document_mask document_ids must be a 1D or 2D tensor")
        assert(type(causal) == "boolean", "document_mask causal must be a boolean")
        local batch = rank == 2 and ids.shape[1] or 1
        local time = rank == 2 and ids.shape[2] or ids.shape[1]
        return { shape = rank == 2 and { batch, time, time } or { time, time }, dtype = "float32",
            rank = rank, batch = batch, time = time, causal = causal }
    end,
    forward = {
        cpu = function(output, plan, inputs)
            if output.count == 0 then return end
            local ids = inputs[1]
            fill(output.buffer.data, plan, ids.buffer.data, ids.offset)
        end,
        cuda = function(output, plan, inputs)
            if output.count == 0 then return end
            local source, offset = host_pointer(inputs[1])
            local host = memory.allocate(output.count, float32, "cpu")
            fill(host, plan, source, offset)
            memory.copy(output.buffer.data, "cuda", host, "cpu", output.count * float32.bytes)
        end,
    },
}

return function(document_ids, options)
    local record, transform = capture.current()
    if not (record and (transform == "ONNX export" or transform == "sm.vmap")) then
        capture.require_eager("building a document mask")
    end
    replay.reject("building a document mask")
    assert(options == nil or type(options) == "table", "document_mask options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(fields[key], "unknown document_mask option: " .. tostring(key))
    end
    assert(options.causal == nil or type(options.causal) == "boolean",
        "document_mask causal must be a boolean")
    local state = assert(tensor.state(document_ids), "document_mask expects an integer document_ids tensor")
    assert(dtype.is_integer(state.buffer.dtype), "document_mask document_ids must be an int32 or int64 tensor")
    assert(#state.shape == 1 or #state.shape == 2,
        "document_mask document_ids must be a 1D or 2D tensor")
    local contiguous = document_ids:contiguous()
    return registry.call("attention_document_mask", contiguous, options.causal ~= false)
end
