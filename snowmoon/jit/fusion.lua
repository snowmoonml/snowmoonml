-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")

local max_steps = 12

local function consumers(graph)
    local uses = {}
    for index, node in ipairs(graph.nodes) do
        for _, slot in pairs(node.refs) do
            uses[slot] = (uses[slot] == nil or uses[slot] == index) and index or false
        end
    end
    for _, slot in ipairs(graph.outputs) do uses[slot] = false end
    return uses
end

local function region(graph, start, last)
    local leaves, by_slot, program = {}, {}, {}
    local first_output = graph.inputs + start
    for index = start, last do
        local node = graph.nodes[index]
        local operands = {}
        for arg = 1, node.count do
            local slot = node.refs[arg]
            if slot and slot >= first_output then
                operands[arg] = { step = slot - first_output + 1 }
            else
                local input = by_slot[slot]
                if not input then
                    input = #leaves + 1
                    if slot then
                        leaves[input], by_slot[slot] = { slot = slot }, input
                    else
                        leaves[input] = { scalar = dtype.scalar(node.args[arg]) }
                    end
                end
                operands[arg] = { input = input }
            end
        end
        program[#program + 1] = { name = node.name, operation = node.pointwise, operands = operands }
    end
    local output = graph.nodes[last]
    local kernel
    return { last = last, run = function(values)
        kernel = kernel or registry.fuse(program, leaves, output.shape, output.device, output.dtype)
        return kernel(values)
    end }
end

return function(graph)
    local uses, regions = consumers(graph), {}
    local nodes = graph.nodes
    local start = 1
    while start < #nodes do
        local first, last = nodes[start], start
        if first.pointwise and (first.device == "cpu" or first.device == "cuda") then
            while last - start + 1 < max_steps and uses[graph.inputs + last] == last + 1 do
                local next_node = nodes[last + 1]
                if not next_node.pointwise or next_node.device ~= first.device or next_node.dtype ~= first.dtype
                    or not layout.same_shape(next_node.shape, first.shape) then
                    break
                end
                last = last + 1
            end
        end
        if last > start then regions[start] = region(graph, start, last) end
        start = last + 1
    end
    return regions
end
