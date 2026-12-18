local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local context = require("snowmoon.autograd.operator_context")
local custom = require("snowmoon.autograd.custom_gradient")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { forward = true, backward = true, mutates = true, aliases = true, cuda_kernels = true }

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
            call.tracked = call.tracked or (tape.recording() and tape.requires_grad(value))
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

return function(name, specification)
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
    local definition = specification.backward and custom.rule(name, specification.backward)
    local mutations = copy_mutations(specification.mutates)
    local aliases = copy_alias(specification.aliases, mutations)
    local kernels, compiled = copy_kernels(specification.cuda_kernels), {}
    assert(next(kernels) == nil or implementations.cuda, "operator CUDA kernels require a CUDA implementation")

    return registry.register_extension(name, function(...)
        capture.require_eager(name)
        replay.reject("custom operator callbacks")
        local arguments = custom.pack(...)
        local call = prepare(name, mutations, arguments, definition)
        local forward = assert(implementations[call.device], name .. " is unavailable on " .. call.device)
        local aliased = aliases and arguments[aliases.input]
        assert(not aliases or tensor.state(aliased), name .. " alias requires a tensor at the declared input")
        local readable = {}
        for buffer in pairs(call.inputs) do readable[buffer] = true end
        local handle = context.open(call.device, call.dtype, readable, call.writable, kernels, compiled)
        local ok, results = pcall(function()
            return custom.pack(tape.custom_callback(call.protected, forward, handle, unpack(arguments, 1, arguments.count)))
        end)
        context.close(handle)
        if not ok then error(results, 0) end

        local state = custom.validate_forward(name, results)
        assert(state.buffer.device == call.device, name .. " must return a tensor on its input device")
        validate_alias(name, aliases, aliased, call.inputs, results[1], state)
        if call.tracked then
            assert(not dtype.is_integer(state.buffer.dtype), name .. " backward requires a floating-point output")
            return custom.record(definition, state, results[2], ...)
        end
        return results[1]
    end)
end
