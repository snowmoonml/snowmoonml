-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function replay(gradient, node)
    local graph = { single_use = true }
    return tape.scope(graph, true, function()
        local inputs, partials = {}, {}
        for i, input in ipairs(node.arguments) do
            if node.parents[i] then
                local state = tensor.state(input)
                input = tape.require_grad(tensor.alias(state, state.shape, state.strides, state.offset, state.count), true)
            end
            inputs[i] = input
        end
        local result = node.plan.run(unpack(inputs))
        local accumulated = tape.scope(graph, false, backward.run, graph, result, gradient)
        for i, input in ipairs(inputs) do
            if node.parents[i] then partials[i] = accumulated[input] or tensor.full_like(input, 0, "float32") end
        end
        return unpack(partials, 1, #inputs)
    end)
end

-- Replay a deterministic benchmark region with explicit tensor inputs.
return function(fn, ...)
    if capture.current() or not tape.recording() then return fn(...) end
    local count = select("#", ...)
    local saved, tracked = {}, false
    for i = 1, count do
        local input = select(i, ...)
        assert(tensor.state(input), "checkpoint expects tensor inputs")
        saved[i] = i
        tracked = tape.requires_grad(input) or tracked
    end
    if not tracked then return fn(...) end

    local output = tape.no_grad(fn, ...)
    local state = assert(tensor.state(output), "checkpoint expects one tensor result")
    output = tensor.alias(state, state.shape, state.strides, state.offset, state.count)
    local definition = { name = "checkpoint", arity = count, save_inputs = saved, backward = replay }
    tape.record(definition, output, { run = fn }, ...)
    return output
end
