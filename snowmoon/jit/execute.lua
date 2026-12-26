-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function records_gradients(values)
    if tape.recording() then
        for _, value in ipairs(values) do
            if tape.tracks(value) then return true end
        end
    end
    return false
end

return function(graph, values)
    if graph.constants then
        for index, constant in ipairs(graph.constants) do
            local state = tensor.state(constant)
            values[-index] = tensor.alias(state, state.shape, state.strides, state.offset, state.count)
        end
    end
    local regions = not registry.forward_active() and not records_gradients(values) and graph.regions
    local args, index = {}, 1
    while index <= #graph.nodes do
        local region = regions and regions[index]
        if region then
            values[graph.inputs + region.last] = region.run(values)
            index = region.last + 1
        else
            local node = graph.nodes[index]
            for slot = 1, node.count do
                local ref = node.refs[slot]
                args[slot] = ref and values[ref] or node.args[slot]
            end
            if node.extension then
                values[graph.inputs + index] = registry.replay_extension(node.name, node.extension, unpack(args, 1, node.count))
            else
                values[graph.inputs + index] = registry.call(node.name, unpack(args, 1, node.count))
            end
            index = index + 1
        end
    end
    local outputs = {}
    for index, slot in ipairs(graph.outputs) do outputs[index] = values[slot] end
    return unpack(outputs)
end
