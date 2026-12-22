-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function differentiate(graph, fn, config, ...)
    local inputs, roots = { ... }, {}
    local arity = select("#", ...)
    assert(arity > 0, config.name .. " expects at least one tensor argument")
    local selected = config.argnums
    for slot = 1, selected and #selected or arity do
        local index = selected and selected[slot] or slot
        assert(index <= arity, config.name .. " argnums position exceeds the number of arguments")
        local state = assert(tensor.state(inputs[index]), config.name .. " expects tensor arguments at differentiated positions")
        local root = tape.functional_input(inputs[index], tensor.alias(state, state.shape, state.strides, state.offset, state.count))
        inputs[index], roots[slot] = root, root
    end

    local result, aux = fn(unpack(inputs, 1, arity))
    local state = tensor.state(result)
    assert(state and state.count == 1, config.name .. " expects a scalar tensor result")
    return tape.functional_backward(function(nested)
        local composed = nested or forward.active()
        local accumulated = backward.run(graph, result, nil, nil, nil, nil, composed)
        local gradients = {}
        for slot, root in ipairs(roots) do
            local gradient = accumulated[root]
            gradients[slot] = gradient and gradient * 1 or tensor.full_like(root, 0, dtype.gradient(root:dtype()))
        end
        if config.with_value then
            local value = composed and result or result:detach()
            if config.has_aux then return value, gradients, aux end
            return value, gradients
        end
        return unpack(gradients)
    end)
end

local function transform(fn, config)
    assert(type(fn) == "function", config.name .. " expects a function")
    return function(...)
        local graph = { functional = true }
        return tape.functional_scope(graph, differentiate, graph, fn, config, ...)
    end
end

local function positions(argnums)
    if argnums == nil then return end
    if type(argnums) == "number" then argnums = { argnums } end
    assert(layout.dense_length(argnums, "value_and_grad argnums") > 0, "value_and_grad argnums must be nonempty")
    local seen = {}
    for _, index in ipairs(argnums) do
        assert(index >= 1 and index < 2^53 and index % 1 == 0, "value_and_grad argnums must use positive integer positions")
        assert(not seen[index], "value_and_grad argnums contains a duplicate position")
        seen[index] = true
    end
    return layout.copy(argnums)
end

local functional = {}

function functional.grad(fn)
    return transform(fn, { name = "grad" })
end

function functional.value_and_grad(fn, options)
    assert(options == nil or type(options) == "table", "expected value_and_grad options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "argnums" or (key == "has_aux" and type(value) == "boolean"),
            "invalid value_and_grad option: " .. tostring(key))
    end
    return transform(fn, { name = "value_and_grad", with_value = true, argnums = positions(options.argnums),
        has_aux = options.has_aux })
end

return functional
