-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.nonzero")
local cuda = require("snowmoon.backend.cuda.nonzero")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

local backends = { cpu = cpu, cuda = cuda }

registry.define{
    name = "nonzero_fixed", arity = 1, parameters = 1, internal = true,
    jvp = false,
    bfloat16 = true, integer = true, boolean = true,
    shape = function(inputs, capacity)
        local _, coordinates = layout.contiguous({ capacity, #inputs[1].shape })
        return { shape = { coordinates + 1 }, dtype = "int64", capacity = capacity }
    end,
    forward = { cpu = cpu.fixed, cuda = cuda.fixed },
}

return function(value, options)
    local input = assert(tensor.state(value), "nonzero expects a tensor")
    assert(options == nil or type(options) == "table", "nonzero options must be a table")
    if options then
        for name in pairs(options) do
            assert(name == "capacity", "unknown nonzero option: " .. tostring(name))
        end
    end
    local capacity = options and options.capacity
    local rank = #input.shape
    if capacity ~= nil then
        assert(type(capacity) == "number" and capacity >= 0 and capacity < 2^53 and capacity % 1 == 0,
            "nonzero capacity must be a non-negative integer")
        local packed = registry.call("nonzero_fixed", value, capacity)
        return packed:slice(1, 2):reshape({ capacity, rank }), packed:select(1, 1)
    end

    capture.require_eager("nonzero without a capacity")
    local check = replay.current()
    if check then check(value) end
    local device = input.buffer.device
    local backend = backends[device]
    local count, pass = backend.count(input)
    local result = tensor.empty({ count, rank }, device, "int64")
    local output = tensor.state(result)
    backend.write(output, input, pass)
    if output.count > 0 then
        local bound = 0
        for _, extent in ipairs(input.shape) do bound = math.max(bound, extent) end
        storage.record_index_bounds(output.buffer, 1, bound)
    end
    return result
end
