-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local forward_ad = require("snowmoon.autograd.forward")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

local custom = {}

local function pack(...)
    return { count = select("#", ...), ... }
end

local function scalar(value)
    local kind = type(value)
    return kind == "number" or kind == "boolean" or kind == "string"
end

local function validate_saved(name, saved)
    assert(saved == nil or (type(saved) == "table" and getmetatable(saved) == nil),
        name .. " forward must return a plain saved table or nil")
end

local function save_values(name, saved)
    local values, versions = {}, {}
    for key, value in next, saved or {} do
        assert(type(key) == "number" or type(key) == "string", name .. " saved keys must be numbers or strings")
        local state = tensor.state(value)
        assert(state or scalar(value), name .. " can save tensors and scalar values in a flat table")
        values[key] = value
        if state then versions[key] = storage.version(state.buffer) end
    end
    return { values = values, versions = versions }
end

local function protect(buffers, value)
    local state = tensor.state(value)
    if state then buffers[state.buffer] = true end
    return state
end

local function run_backward(name, callback, gradient, node, output)
    precision.require_builtin_cuda(gradient:device(), name .. " backward")
    local buffers, saved = {}, {}
    protect(buffers, gradient)
    protect(buffers, output)
    for index = 1, node.arity do protect(buffers, node.arguments[index]) end
    for key, value in pairs(node.plan.values) do
        local version = node.plan.versions[key]
        if version ~= nil then
            tape.verify_version(name, "value " .. tostring(key), value, version)
            protect(buffers, value)
        end
        saved[key] = value
    end

    local results = pack(tape.protected_callback(buffers, callback, saved, gradient))
    assert(results.count == node.arity, name .. " backward must return one result per forward argument")
    for index = 1, node.arity do
        local partial = results[index]
        if partial ~= nil then
            local label = name .. " backward result " .. index
            local input = tensor.state(node.arguments[index])
            assert(input and dtype.is_floating(input.buffer.dtype), label .. " must be nil for a nondifferentiable input")
            local state = assert(tensor.state(partial), label .. " must be a tensor or nil")
            assert(layout.same_shape(state.shape, input.shape), label .. " must match the input shape")
            assert(state.buffer.dtype == dtype.gradient(input.buffer.dtype) and state.buffer.device == input.buffer.device,
                label .. " must be " .. dtype.gradient(input.buffer.dtype) .. " on the input device")
        end
    end
    return unpack(results, 1, results.count)
end

function custom.rule(name, backward)
    return { name = name, allow_nil_gradient = true, higher_order = true,
        backward = function(gradient, node, output) return run_backward(name, backward, gradient, node, output) end }
end

function custom.record(definition, state, saved, ...)
    local plan = save_values(definition.name, saved)
    -- A distinct tensor handle lets each call own its node.
    local output = tensor.alias(state, state.shape, state.strides, state.offset, state.count)
    tape.record(definition, select("#", ...), output, plan, ...)
    return output
end

function custom.validate_forward(name, results)
    local state = assert(tensor.state(results[1]), name .. " forward must return a tensor")
    assert(results.count <= 2, name .. " forward returns one tensor and an optional saved table")
    validate_saved(name, results[2])
    return state
end

function custom.wrap(forward, backward, jvp)
    assert(type(forward) == "function" and type(backward) == "function",
        "custom_gradient expects forward and backward functions")
    assert(jvp == nil or type(jvp) == "function", "custom_gradient jvp must be a function")
    local definition = custom.rule("custom_gradient", backward)
    return function(...)
        capture.require_eager("custom_gradient")
        replay.reject("custom_gradient callbacks")
        local arguments = pack(...)
        local arity, buffers = arguments.count, {}
        local tangents, has_tangent = {}, false
        for index = 1, arity do
            local value = arguments[index]
            local input = protect(buffers, value)
            if input then precision.require_builtin_cuda(input.buffer.device, definition.name) end
            assert(input or value == nil or scalar(value),
                "custom_gradient arguments must be tensors, scalar values, or nil")
            local tangent = forward_ad.tangent(value)
            tangents[index] = tangent
            if tangent then has_tangent = true end
        end
        if has_tangent and jvp == nil then
            error("jvp is unavailable for custom_gradient", 0)
        end

        local results = pack(forward_ad.suspend(tape.custom_callback, buffers, forward,
            unpack(arguments, 1, arity)))
        local state = custom.validate_forward(definition.name, results)
        precision.require_builtin_cuda(state.buffer.device, definition.name)
        assert(dtype.is_floating(state.buffer.dtype), "custom_gradient forward output must be a floating-point tensor")
        assert(not buffers[state.buffer], "custom_gradient forward output must not alias an input")
        local output = custom.record(definition, state, results[2], ...)
        if has_tangent then
            local rule_buffers = {}
            for buffer in pairs(buffers) do rule_buffers[buffer] = true end
            protect(rule_buffers, output)
            local saved = results[2]
            local saved_copy
            if saved then
                saved_copy = {}
                for key, value in pairs(saved) do saved_copy[key] = value end
                for _, value in pairs(saved) do protect(rule_buffers, value) end
            end
            for index = 1, arity do protect(rule_buffers, tangents[index]) end
            forward_ad.rule("custom_gradient", output, tape.protected_callback, rule_buffers, jvp,
                saved_copy, output, unpack(tangents, 1, arity))
        end
        return output
    end
end

custom.pack = pack
custom.is_scalar = scalar

return custom
