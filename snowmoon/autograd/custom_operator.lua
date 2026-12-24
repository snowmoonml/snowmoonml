-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local forward_ad = require("snowmoon.autograd.forward")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local context = require("snowmoon.autograd.operator_context")
local inference = require("snowmoon.autograd.operator_inference")
local custom = require("snowmoon.autograd.custom_gradient")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { forward = true, backward = true, jvp = true, mutates = true, aliases = true, cuda_kernels = true, infer = true }
local contracts = setmetatable({}, { __mode = "k" })

local function position(value)
    return type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0
end

local function copy_mutations(value)
    if value == nil then return {} end
    layout.dense_length(value, "mutates")
    local mutations = {}
    for _, slot in ipairs(value) do
        assert(position(slot), "mutates must name positive argument positions")
        assert(not mutations[slot], "mutates must name each argument at most once")
        mutations[slot] = true
    end
    return mutations
end

local function copy_alias(value, mutations)
    if value == nil then return nil end
    assert(type(value) == "table", "aliases must name an input and kind")
    for key in pairs(value) do assert(key == "input" or key == "kind", "unknown aliases field: " .. tostring(key)) end
    assert(position(value.input), "aliases.input must be a positive argument position")
    assert(value.kind == "view" or value.kind == "identity", "aliases.kind must be 'view' or 'identity'")
    assert(value.kind ~= "identity" or mutations[value.input], "identity alias requires a declared mutation of that input")
    return { input = value.input, kind = value.kind }
end

local function copy_kernels(value)
    if value == nil then return {} end
    assert(type(value) == "table", "cuda_kernels must map names to source strings")
    local kernels = {}
    for name, source in pairs(value) do
        assert(type(name) == "string" and name:match("^[%a_][%w_]*$"), "invalid CUDA kernel name")
        assert(type(source) == "string" and source ~= "", "CUDA kernel source must be a nonempty string")
        kernels[name] = source
    end
    return kernels
end

local function prepare(name, mutations, arguments, definition)
    local call = { inputs = {}, writable = {}, protected = {}, tracked = false }
    for index = 1, arguments.count do
        local value = arguments[index]
        local state = tensor.state(value)
        if state then
            local buffer = state.buffer
            assert(call.device == nil or call.device == buffer.device, name .. " requires tensors on the same device")
            call.device, call.dtype = buffer.device, call.dtype or buffer.dtype
            call.inputs[buffer] = true
            call.tracked = call.tracked or tape.tracks(value)
            if mutations[index] then
                tape.assert_writes_allowed(value)
                tensor.assert_writable(state)
                call.writable[buffer] = true
            else
                call.protected[buffer] = true
            end
        else
            assert(value == nil or custom.is_scalar(value), name .. " arguments must be tensors, scalar values, or nil")
        end
    end
    assert(call.device, name .. " requires at least one tensor argument")
    for slot in pairs(mutations) do
        assert(tensor.state(arguments[slot]), name .. " mutation requires a tensor at input " .. slot)
    end
    for buffer in pairs(call.writable) do
        assert(not call.protected[buffer], name .. " writable input shares storage with a read-only input")
    end
    assert(not call.tracked or next(mutations) == nil, name .. " tracked mutations require no_grad")
    assert(not call.tracked or definition, name .. " has no backward rule")
    return call
end

local function validate_alias(name, aliases, aliased, input_buffers, output, state)
    if not aliases then
        assert(not input_buffers[state.buffer], name .. " returned an undeclared input alias")
        return
    end
    local input = tensor.state(aliased)
    assert(state.buffer == input.buffer, name .. " output did not alias its declared input")
    if aliases.kind == "identity" then
        assert(output == aliased, name .. " must return its declared input for an identity alias")
    else
        assert(output ~= aliased, name .. " must return a view for a declared view alias")
    end
end

local function register(name, specification)
    capture.require_eager("registering an operator")
    assert(type(name) == "string" and name:match("^[%a_][%w_]*::[%a_][%w_]*$"),
        "operator name must be namespaced as 'package::name'")
    assert(not name:match("^snowmoon::"), "the snowmoon operator namespace is reserved")
    assert(type(specification) == "table", "operator specification must be a table")
    for key in pairs(specification) do assert(fields[key], "unknown operator field: " .. tostring(key)) end
    assert(type(specification.forward) == "table", "operator forward must map devices to functions")
    local implementations = {}
    for device, implementation in pairs(specification.forward) do
        assert(device == "cpu" or device == "cuda", "operator device must be cpu or cuda")
        assert(type(implementation) == "function", "operator device implementation must be a function")
        implementations[device] = implementation
    end
    assert(next(implementations), "operator requires a forward implementation")
    assert(specification.backward == nil or type(specification.backward) == "function",
        "operator backward must be a function")
    assert(specification.jvp == nil or type(specification.jvp) == "function",
        "operator jvp must be a function")
    local infer = specification.infer
    assert(infer == nil or type(infer) == "function", "operator infer must be a function")
    local definition = specification.backward and custom.rule(name, specification.backward)
    local forward_rule = specification.jvp
    local mutations = copy_mutations(specification.mutates)
    local aliases = copy_alias(specification.aliases, mutations)
    local kernels, compiled = copy_kernels(specification.cuda_kernels), {}
    assert(next(kernels) == nil or implementations.cuda, "operator CUDA kernels require a CUDA implementation")

    local function execute(expected, ...)
        replay.reject("custom operator callbacks")
        local active = forward_ad.active()
        if active then
            assert(next(mutations) == nil, "in-place tensor writes are unavailable inside jvp")
        end
        local arguments = custom.pack(...)
        local call = prepare(name, mutations, arguments, definition)
        precision.require_builtin_cuda(call.device, name)
        local tangents, has_tangent
        if active then
            tangents, has_tangent = {}, false
            for index = 1, arguments.count do
                local tangent = forward_ad.tangent(arguments[index])
                tangents[index] = tangent
                if tangent then has_tangent = true end
            end
            if has_tangent then
                assert(forward_rule, "jvp is unavailable for custom operator " .. name)
            end
        end
        local forward = assert(implementations[call.device], name .. " is unavailable on " .. call.device)
        local aliased = aliases and arguments[aliases.input]
        assert(not aliases or tensor.state(aliased), name .. " alias requires a tensor at the declared input")
        local readable = {}
        for buffer in pairs(call.inputs) do readable[buffer] = true end
        local handle = context.open(call.device, call.dtype, readable, call.writable, kernels, compiled)
        local ok, results = pcall(function()
            return custom.pack(forward_ad.suspend(tape.custom_callback, call.protected, forward,
                handle, unpack(arguments, 1, arguments.count)))
        end)
        context.close(handle)
        if not ok then error(results, 0) end

        local state = custom.validate_forward(name, results)
        assert(state.buffer.device == call.device, name .. " must return a tensor on its input device")
        validate_alias(name, aliases, aliased, call.inputs, results[1], state)
        if expected then inference.verify(name, expected, state, tensor.state(aliased)) end
        local output = results[1]
        if call.tracked then
            assert(dtype.is_floating(state.buffer.dtype), name .. " backward requires a floating-point output")
            output = custom.record(definition, state, results[2], ...)
        end
        if has_tangent then
            local rule_buffers = {}
            for buffer in pairs(call.protected) do rule_buffers[buffer] = true end
            for buffer in pairs(call.writable) do rule_buffers[buffer] = true end
            local function protect(value)
                local value_state = tensor.state(value)
                if value_state then rule_buffers[value_state.buffer] = true end
            end
            protect(output)
            local saved_copy
            if results[2] then
                saved_copy = {}
                for key, value in pairs(results[2]) do
                    saved_copy[key] = value
                    protect(value)
                end
            end
            for index = 1, arguments.count do protect(tangents[index]) end
            forward_ad.rule(name, output, tape.protected_callback, rule_buffers, forward_rule,
                saved_copy, output, unpack(tangents, 1, arguments.count))
        end
        return output
    end

    local operation = registry.register_extension(name, function(...)
        local record, transform = capture.current()
        if not record then return execute(nil, ...) end
        if transform ~= "sm.jit" then
            if transform == "sm.vmap" and next(mutations) == nil then
                error(name .. " is unavailable inside sm.vmap: custom operator", 2)
            end
            capture.require_eager(name)
        end
        local args = custom.pack(...)
        local call = prepare(name, mutations, args, definition)
        assert(implementations[call.device], name .. " is unavailable on " .. call.device)
        assert(not aliases or tensor.state(args[aliases.input]), name .. " alias requires a tensor at its declared input")
        local output, metadata = inference.capture(name, infer, aliases, args, call.device, call.dtype)
        record(name, output, metadata, ...)
        return output
    end, execute)
    contracts[operation] = { name = name, mutates = mutations, backward = definition ~= nil, jvp = forward_rule ~= nil }
    return operation
end

return { register = register, contracts = contracts }
