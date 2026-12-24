-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local forward_ad = require("snowmoon.autograd.forward")
local custom = require("snowmoon.autograd.custom_gradient")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local prng = require("snowmoon.core.prng")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local remat = {}

local function alias(state)
    return tensor.alias(state, state.shape, state.strides, state.offset, state.count)
end

local function invoke(outer, fn, ...)
    local function check(value)
        assert(not tape.tracked_in(outer, value), "remat requires captured gradient tensors to be passed as arguments")
    end
    local function run(...)
        local outputs = custom.pack(fn(...))
        local state = tensor.state(outputs[1])
        assert(outputs.count == 1 and state and dtype.is_floating(state.buffer.dtype),
            "remat expects one floating-point tensor result")
        check(outputs[1])
        return outputs[1]
    end
    return replay.scope(check, run, ...)
end

-- Return the gradients for the region's arguments without publishing to .grad.
function remat.differentiate(fn, args, parents, count, seed, modes, expected)
    local outer = tape.graph()
    local graph = { single_use = expected and expected.single_use }
    return tape.scope(graph, true, function()
        local inputs = {}
        for i = 1, count do
            local state = tensor.state(args[i])
            inputs[i] = state and alias(state) or args[i]
            if state then forward_ad.alias(args[i], inputs[i]) end
            if parents[i] then tape.require_grad(inputs[i], true) end
        end
        local replay_modes = { matmul = modes.matmul, autocast = modes.autocast, activations = modes.activations,
            deterministic = modes.deterministic or precision.is_deterministic() }
        local result = precision.restore_modes(replay_modes, invoke, outer, fn, unpack(inputs, 1, count))
        local state = tensor.state(result)
        if expected then
            assert(state.buffer.dtype == expected.dtype and state.buffer.device == expected.device
                and layout.same_shape(state.shape, expected.shape), "remat replay returned different tensor metadata")
        end
        local accumulated
        if replay_modes.deterministic and not precision.is_deterministic() then
            accumulated = precision.deterministic(tape.scope, graph, false, backward.run,
                graph, result, seed, nil, nil, true)
        else
            accumulated = tape.scope(graph, false, backward.run, graph, result, seed, nil, nil, true)
        end
        local partials = {}
        for i = 1, count do
            partials[i] = parents[i] and accumulated[inputs[i]] or nil
        end
        return result, partials
    end)
end

local function backward_region(gradient, node)
    local plan = node.plan
    local _, partials = remat.differentiate(plan.fn, node.arguments, node.parents,
        node.arity, gradient, plan.modes, plan.output)
    return unpack(partials, 1, node.arity)
end

function remat.wrap(fn)
    assert(type(fn) == "function", "remat expects a function")
    return function(...)
        capture.require_eager("remat")
        replay.reject("nested remat")
        -- Keep higher-order differentiation correct by falling back to the
        -- ordinary differentiable graph; rematerialization is a memory
        -- optimization and must not change derivative semantics.
        if tape.higher_order() or not tape.recording() then return fn(...) end
        local outer = tape.graph()
        if forward_ad.active() then
            -- If an outer reverse pass tracks a primal or its tangent, record
            -- the ordinary graph so the tangent computation keeps its reverse
            -- dependency instead of being isolated in a local remat tape.
            for index = 1, select("#", ...) do
                local value = select(index, ...)
                local tangent = forward_ad.tangent(value)
                if tape.tracked_in(outer, value) or (tangent and tape.tracked_in(outer, tangent)) then
                    return fn(...)
                end
            end
        end
        local arity, inputs, saved, tracked = select("#", ...), {}, {}, {}
        for i = 1, arity do
            local value = select(i, ...)
            local state = tensor.state(value)
            assert(state or value == nil or custom.is_scalar(value) or prng.is_key(value),
                "remat arguments must be tensors, scalars, or immutable random keys")
            inputs[i] = state and alias(state) or value
            if state then
                forward_ad.alias(value, inputs[i])
                saved[#saved + 1] = i
                tracked[i] = tape.tracked_in(outer, value)
            end
        end
        local modes = precision.modes()
        -- Preserve gradient-aware kernel routing on the first pass. The
        -- temporary tape is local to this call and never becomes the outer node.
        local result = tape.scope({ single_use = outer.single_use }, true, function()
            for i = 1, arity do
                if tracked[i] then tape.require_grad(inputs[i], true) end
            end
            return invoke(outer, fn, unpack(inputs, 1, arity))
        end)
        local state = tensor.state(result)
        local definition = { name = "remat", arity = arity, save_inputs = saved, higher_order = true,
            backward = backward_region, allow_nil_gradient = true }
        local output = alias(state)
        forward_ad.alias(result, output)
        tape.record(definition, arity, output, { fn = fn, modes = modes,
            output = { dtype = state.buffer.dtype, device = state.buffer.device, shape = state.shape,
                single_use = outer.single_use } }, ...)
        return output
    end
end

return remat
