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
local function fill(data, plan)
    local queries, keys = plan.shape[1], plan.shape[2]
    for row = 1, queries do
        local last = row + plan.offset
        local earliest = last - plan.window + 1
        local base = (row - 1) * keys
        for column = 1, keys do
            local allowed = column <= last and (column >= earliest
                or (plan.sinks > 0 and column <= plan.sinks))
            data[base + column - 1] = allowed and 1 or 0
        end
    end
end

registry.define{
    name = "attention_scope_mask", arity = 1, parameters = 5, internal = true, bfloat16 = true,
    jvp = false,
    shape = function(_, queries, keys, offset, window, sinks)
        exact(queries, "attention_scope_mask queries", 0)
        exact(keys, "attention_scope_mask keys", 0)
        assert(type(offset) == "number" and offset == math.floor(offset) and math.abs(offset) < 2^53,
            "attention_scope_mask offset must be an exact integer")
        exact(window, "attention_scope_mask window_size", 1)
        exact(sinks, "attention_scope_mask sink_tokens", 0)
        return { shape = { queries, keys }, dtype = "float32",
            offset = offset, window = window, sinks = sinks }
    end,
    forward = {
        cpu = function(output, plan) fill(output.buffer.data, plan) end,
        cuda = function(output, plan)
            local host = memory.allocate(output.count, float32, "cpu")
            fill(host, plan)
            memory.copy(output.buffer.data, "cuda", host, "cpu", output.count * float32.bytes)
        end,
    },
}

return function(anchor, queries, keys, offset, window, sinks)
    return registry.call("attention_scope_mask", anchor, queries, keys, offset, window, sinks)
end
