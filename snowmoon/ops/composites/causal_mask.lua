-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")

local float32 = dtype.resolve("float32")

local function fill(data, shape, offset)
    local queries, keys = unpack(shape)
    for row = 1, queries do
        local last = row + offset
        local base = (row - 1) * keys
        for column = 1, keys do data[base + column - 1] = column <= last and 1 or 0 end
    end
end

registry.define{
    name = "attention_causal_mask", arity = 1, parameters = 3, internal = true, bfloat16 = true, float64 = true,
    jvp = false,
    shape = function(inputs, queries, keys, offset)
        local format = inputs[1].buffer.dtype == "float64" and "float64" or "float32"
        return { shape = { queries, keys }, offset = offset, dtype = format }
    end,
    forward = {
        cpu = function(output, plan) fill(output.buffer.data, plan.shape, plan.offset) end,
        cuda = function(output, plan)
            local format = dtype.resolve(plan.dtype)
            local host = memory.allocate(output.count, format, "cpu")
            fill(host, plan.shape, plan.offset)
            memory.copy(output.buffer.data, "cuda", host, "cpu", output.count * format.bytes)
        end,
    },
}

return function(anchor, queries, keys, offset)
    return registry.call("attention_causal_mask", anchor, queries, keys, offset)
end
