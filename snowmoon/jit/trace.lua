-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

return function(fn, inputs, allow_constants, transform)
    if transform ~= "sm.vmap" then capture.require_eager("nested capture") end
    local slots, proxies, inputs_seen = {}, {}, {}
    for index, value in ipairs(inputs) do
        local state = tensor.state(value)
        local proxy = inputs_seen[value]
        if not proxy then
            proxy = state and tensor.symbolic(state.shape, state.buffer.device, state.buffer.dtype,
                state.strides, state.count) or prng.symbolic_key()
            slots[proxy], inputs_seen[value] = index, proxy
        end
        proxies[index] = proxy
    end

    local nodes, constants, constant_slots = {}, {}, {}
    local function reference(value)
        local slot = slots[value]
        if slot then return slot end
        local state = tensor.state(value)
        if allow_constants and state then
            assert(transform == "sm.vmap" or not state.buffer.symbolic, "cannot export a tensor from another trace")
            if not constant_slots[value] then
                constants[#constants + 1] = value
                constant_slots[value] = -#constants
            end
            return constant_slots[value]
        end
    end
    local function record(name, output, extension, ...)
        local count = select("#", ...)
        local args, refs = {}, {}
        local pointwise = registry.pointwise(name)
        for index = 1, count do
            local value = select(index, ...)
            if type(value) == "table" then
                local slot = reference(value)
                if slot then
                    refs[index] = slot
                    local input = tensor.state(value)
                    if not input or input.buffer.dtype == "bool" then pointwise = nil end
                elseif prng.is_key(value) then
                    assert(not prng.is_symbolic_key(value), "cannot capture a random key from another trace")
                    args[index] = value
                else
                    assert(not tensor.state(value), "pass external tensors as sm.jit arguments")
                    layout.dense_length(value, "sm.jit literal array")
                    args[index] = layout.copy(value)
                end
            else
                args[index] = value
            end
        end
        local state = tensor.state(output)
        local node = { name = name, count = count, args = args, refs = refs, extension = extension }
        if state then
            node.shape, node.device, node.dtype = state.shape, state.buffer.device, state.buffer.dtype
            node.pointwise = (transform == "sm.vmap" or node.dtype ~= "float64") and pointwise or nil
        end
        nodes[#nodes + 1] = node
        slots[output] = #inputs + #nodes
    end

    local function outputs(...)
        local count = select("#", ...)
        assert(count > 0, (transform or "sm.jit") .. " functions must return tensors")
        local result = {}
        for index = 1, count do
            local value = select(index, ...)
            result[index] = assert(tensor.state(value) and reference(value), "captured functions must return captured tensors")
        end
        return result
    end

    local graph = { nodes = nodes, inputs = #inputs,
        outputs = outputs(capture.run(transform or "sm.jit", record, fn, unpack(proxies))) }
    graph.constants = constants
    return graph
end
