-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")

local float32 = dtype.resolve("float32")
local function exact(value, label, minimum)
    assert(type(value) == "number" and value == math.floor(value) and value >= minimum and value < 2^53,
        label .. " must be an exact integer >= " .. tostring(minimum))
    return value
end

local function fill(output, plan, source, offset)
    local count = plan.positions
    local positions = {}
    for index = 0, count - 1 do positions[index] = tonumber(source[offset + index]) end
    for row = 1, plan.queries do
        local query_position = plan.offset + row
        local earliest = query_position - plan.window + 1
        local base = (row - 1) * count
        for column = 0, count - 1 do
            local key_position = positions[column]
            local allowed = key_position <= query_position
                and (key_position >= earliest or (plan.sinks > 0 and key_position <= plan.sinks))
            output[base + column] = allowed and 1 or 0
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
    name = "attention_position_mask", arity = 1, parameters = 4, internal = true, integer = true,
    jvp = false,
    shape = function(inputs, queries, offset, window, sinks)
        local positions = inputs[1]
        assert(#positions.shape == 1, "attention_position_mask key positions must be a 1D tensor")
        exact(queries, "attention_position_mask queries", 0)
        assert(type(offset) == "number" and offset == math.floor(offset) and math.abs(offset) < 2^53,
            "attention_position_mask offset must be an exact integer")
        exact(window, "attention_position_mask window_size", 1)
        exact(sinks, "attention_position_mask sink_tokens", 0)
        return { shape = { queries, positions.shape[1] }, dtype = "float32",
            queries = queries, positions = positions.shape[1], offset = offset, window = window, sinks = sinks }
    end,
    forward = {
        cpu = function(output, plan, inputs)
            if output.count == 0 then return end
            local state = inputs[1]
            fill(output.buffer.data, plan, state.buffer.data, state.offset)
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

return function(key_positions, queries, offset, window, sinks)
    return registry.call("attention_position_mask", key_positions:contiguous(), queries, offset, window, sinks)
end
