-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local capture = require("snowmoon.core.capture")
local datatype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local registry = {}
local operations, public, pointwise = {}, {}, {}
local extensions = {}
local copy = { cpu = cpu.copy, cuda = cuda.copy, metal = metal.copy, rocm = rocm.copy }
local observer
local forward_observer
local profile_hook

local function autocast_arguments(definition, arity, ...)
    local force_float32 = definition.autocast_float32 and precision.get("activations") ~= "float32"
    if definition.bfloat16 and definition.float16 and not force_float32 then return ... end
    local arguments
    for index = 1, arity do
        local value = select(index, ...)
        local state = tensor.state(value)
        if state and state.buffer.device == "cuda" then
            local name = state.buffer.dtype
            if datatype.is_narrow_float(name) and (force_float32 or not definition[name]) then
                assert(index ~= definition.index_argument, "indices must be integer tensors")
                arguments = arguments or { ... }
                arguments[index] = operations.cast(value, "float32")
            end
        end
    end
    if not arguments then return ... end
    return unpack(arguments, 1, select("#", ...))
end

local function half_matmul_arguments(a, b)
    local left, right = tensor.state(a), tensor.state(b)
    if left and right and left.buffer.device == "cuda" and right.buffer.device == "cuda" then
        local lhs, rhs = left.buffer.dtype, right.buffer.dtype
        if (lhs == "float32" or datatype.is_narrow_float(lhs))
            and (rhs == "float32" or datatype.is_narrow_float(rhs)) then
            if lhs ~= "float16" then a = operations.cast(a, "float16") end
            if rhs ~= "float16" then b = operations.cast(b, "float16") end
        end
    end
    return a, b
end

local function prepare(definition, arity, tracing, ...)
    local count = select("#", ...)
    assert(arity > 0 and count >= arity and count <= arity + (definition.parameters or 0),
        "wrong number of arguments for " .. definition.name)
    local inputs, device, dtype = {}, nil, nil
    local check_replay = replay.current()
    local has_scalar
    for index = 1, arity do
        local value = select(index, ...)
        local state = tensor.state(value)
        if state then
            if check_replay then check_replay(value) end
            local buffer = state.buffer
            assert(tracing or not buffer.symbolic, "symbolic tensor used outside sm.jit capture")
            assert(device == nil or device == buffer.device, "tensor devices must match")
            device = buffer.device
            if buffer.dtype == "float64" then
                assert(definition.float64, definition.name .. " does not support float64 tensors")
            end
            if buffer.dtype == "float16" then
                assert(definition.float16, definition.name .. " requires float32 tensors; use cast('float32')")
            end
            local boolean_mask = definition.boolean_mask and index == definition.mask_argument and buffer.dtype == "bool"
            if index == definition.index_argument then
                assert(datatype.is_integer(buffer.dtype), definition.name .. " expects int32 or int64 indices; use sm.indices")
            elseif not boolean_mask then
                assert(buffer.dtype ~= "bool" or definition.boolean, definition.name .. " does not support boolean tensors")
                local matches = dtype == nil or dtype == buffer.dtype
                local mixed_matmul = not matches and definition.autocast_matmul and device == "cuda"
                    and precision.get("autocast") == "bfloat16"
                    and (dtype == "float32" or dtype == "bfloat16")
                    and (buffer.dtype == "float32" or buffer.dtype == "bfloat16")
                assert(definition.mixed_dtypes or matches or mixed_matmul, "tensor dtypes must match")
                dtype = dtype or buffer.dtype
            end
            inputs[index] = state
        else
            assert(definition.scalars and type(value) == "number",
                definition.name .. " expects a tensor at argument " .. index)
            has_scalar = true
            inputs[index] = { scalar = value, shape = {}, strides = {}, offset = 0 }
        end
    end
    assert(dtype ~= "bfloat16" or definition.bfloat16,
        definition.name .. " requires float32 tensors; use cast('float32')")
    assert(not datatype.is_integer(dtype) or definition.integer,
        definition.name .. " does not support integer tensors")
    if has_scalar and dtype ~= "float64" then
        for _, input in ipairs(inputs) do
            if input.scalar ~= nil then input.scalar = datatype.scalar(input.scalar) end
        end
    end
    local plan = definition.shape(inputs, select(arity + 1, ...))
    assert(plan.dtype ~= "float16" or definition.float16, definition.name .. " does not support float16 output")
    assert(plan.dtype ~= "float64" or definition.float64, definition.name .. " does not support float64 output")
    return inputs, plan, device or "cpu", dtype or "float32"
end

local function tracks_inputs(arity, ...)
    if observer and observer.recording() then
        for index = 1, arity do
            if observer.tracks((select(index, ...))) then return true end
        end
    end
    if forward_observer and forward_observer.active() then
        for index = 1, arity do
            if forward_observer.tracks((select(index, ...))) then return true end
        end
    end
    return false
end

local function execute(definition, arity, inplace, ...)
    local inputs, plan, device, dtype = prepare(definition, arity, false, ...)
    if (definition.autocast_output or definition.activation_output) and not inplace
        and dtype == "float32" and device == "cuda" and not registry.higher_order() then
        local storage = precision.get("activations")
        if definition.activation_output and datatype.is_narrow_float(storage) then
            plan.dtype = storage
        elseif definition.autocast_output and precision.get("autocast") == "bfloat16"
            and definition.autocast_output(plan) then
            plan.dtype = "bfloat16"
        end
    end
    local output_device = plan.device or device
    local output_dtype = plan.dtype or dtype
    local backend = device ~= "cpu" and device or output_device
    local forward = assert(definition.forward[backend], definition.name .. " is unavailable on " .. backend)
    local tracked = definition.forward_tracked
    if tracked and not inplace and tracks_inputs(arity, ...) then
        forward = tracked[backend] or forward
    end
    if definition.view then
        return forward(inputs[1], plan), plan
    end

    local destination = inputs[1]
    if inplace then
        assert(destination.buffer, "in-place operations require a tensor destination")
        assert(layout.same_shape(destination.shape, plan.shape), "in-place operation would change the shape")
        assert(output_dtype == dtype, "in-place operation would change the dtype")
        tensor.assert_writable(destination)
    end

    local result = tensor.empty(plan.shape, output_device, output_dtype, plan.strides)
    local output = tensor.state(result)
    forward(output, plan, inputs)
    if inplace then
        copy[device](destination, output)
        tensor.bump(destination)
        return (select(1, ...))
    end
    return result, plan
end

function registry.define(definition)
    local function register(name, inplace, metamethod)
        assert(operations[name] == nil, "operation already registered: " .. name)
        local function apply(record, ...)
            local arity = definition.variadic and (select("#", ...) - definition.parameters) or definition.arity
            if record then
                if inplace then capture.require_eager("using in-place operators") end
                local inputs, plan, device, dtype = prepare(definition, arity, true, ...)
                local result
                if definition.view and inputs[1].buffer.symbolic then
                    result = tensor.alias(inputs[1], plan.shape, plan.strides, plan.offset, plan.count)
                else
                    result = tensor.symbolic(plan.shape, plan.device or device, plan.dtype or dtype,
                        plan.strides, plan.count, plan.offset)
                end
                record(name, result, nil, ...)
                return result
            end
            if definition.reference then
                if tracks_inputs(arity, ...) then return definition.reference(...) end
                if forward_observer and forward_observer.active() then
                    for i = 1, arity do
                        if forward_observer.tracks((select(i, ...))) then return definition.reference(...) end
                    end
                end
            end
            if inplace and observer then
                observer.before_write(arity, ...)
            end
            local result, plan
            if profile_hook then
                local token = profile_hook.enter(name, definition.view == true)
                local results = { pcall(execute, definition, arity, inplace, ...) }
                profile_hook.leave(token)
                if not results[1] then error(results[2], 0) end
                result, plan = results[2], results[3]
            else
                result, plan = execute(definition, arity, inplace, ...)
            end
            if not inplace and observer and definition.backward then
                observer.record(definition, arity, result, plan, ...)
            end
            if not inplace and forward_observer and forward_observer.active() then
                forward_observer.record(definition, arity, result, plan, ...)
            end
            return result
        end
        local function run(...)
            local record = capture.current()
            if not inplace and not record then
                if definition.autocast_matmul and select("#", ...) == 2 and not registry.higher_order()
                    and (precision.get("autocast") == "float16" or precision.get("matmul") == "float16") then
                    return apply(nil, half_matmul_arguments(...))
                end
                if precision.get("autocast") ~= "float32" then
                    local arity = definition.variadic and (select("#", ...) - definition.parameters) or definition.arity
                    return apply(nil, autocast_arguments(definition, arity, ...))
                end
            end
            return apply(record, ...)
        end
        operations[name] = run
        if not definition.internal then
            public[name] = run
            tensor.bind(name, run, metamethod)
        end
    end
    register(definition.name, false, definition.metamethod)
    pointwise[definition.name] = definition.pointwise
    if definition.inplace then
        register(definition.name .. "_", true)
    end
end

function registry.register_extension(name, handler, replay_handler)
    assert(operations[name] == nil, "operation already registered: " .. name)
    operations[name] = handler
    extensions[name] = replay_handler
    return handler
end

function registry.call(name, ...)
    return operations[name](...)
end

function registry.replay_extension(name, metadata, ...)
    return extensions[name](metadata, ...)
end

function registry.observe_profile(hook)
    assert(hook == nil or (type(hook) == "table" and type(hook.enter) == "function"
        and type(hook.leave) == "function"), "profile hook must provide enter and leave callbacks")
    profile_hook = hook
    return hook
end

function registry.higher_order()
    return (observer and observer.higher_order()) or registry.forward_active()
end

function registry.tracked(value)
    return observer ~= nil and observer.recording() and observer.tracks(value) == true
end

function registry.forward_active()
    return forward_observer and forward_observer.active()
end

-- Backward passes a selection from its own dense gradient as the destination.
function registry.add_gradient_slice(destination, source)
    local target, input = tensor.state(destination), tensor.state(source)
    if target.buffer.device == "cuda" and input.buffer.device == "cuda"
        and target.buffer.dtype == "float32" and input.buffer.dtype == "float32"
        and target.buffer ~= input.buffer and #target.shape <= 4 and layout.same_shape(target.shape, input.shape) then
        cuda.add_gradient_slice(target, input)
        tensor.bump(target)
    else
        registry.call("add_", destination, source)
    end
end

function registry.copy_into(destination, source)
    capture.require_eager("in-place tensor writes")
    local target, input = tensor.state(destination), tensor.state(source)
    assert(target and input, "copy_ expects tensors")
    assert(layout.same_shape(target.shape, input.shape), "copy_ requires matching shapes")
    local device, dtype = target.buffer.device, target.buffer.dtype
    assert(dtype == input.buffer.dtype, "copy_ requires matching dtypes")
    tensor.assert_writable(target)
    if observer then observer.before_write(2, destination, source) end
    if target.count > 0 then
        if target.buffer == input.buffer or not layout.is_contiguous(input) then
            input = tensor.state(registry.call("to", source, device))
        end
        if (device == "metal" or device == "rocm") and input.buffer.device == device then
            copy[device](target, input)
        elseif layout.is_contiguous(target) then
            local bytes = target.count * datatype.resolve(dtype).bytes
            memory.copy(target.buffer.data + target.offset, device, input.buffer.data + input.offset,
                input.buffer.device, bytes, input)
        else
            if input.buffer.device ~= device then
                input = tensor.state(registry.call("to", source, device))
            end
            copy[device](target, input)
        end
    end
    tensor.bump(target)
    return destination
end

function registry.update_buffer(destination, source)
    local record, transform = capture.current()
    if not record then
        if observer then return observer.no_grad(registry.copy_into, destination, source) end
        return registry.copy_into(destination, source)
    end
    assert(transform == "sm.jit", "buffer updates are unavailable inside " .. transform)
    local target, input = tensor.state(destination), tensor.state(source)
    assert(target and input and target.buffer.symbolic, "buffer update requires a captured destination and tensor source")
    assert(layout.same_shape(target.shape, input.shape), "copy_ requires matching shapes")
    assert(target.buffer.dtype == input.buffer.dtype, "copy_ requires matching dtypes")
    tensor.assert_writable(target)
    record("update_buffer", destination, nil, destination, source)
    return destination
end

operations.update_buffer = registry.update_buffer

function registry.pointwise(name)
    return pointwise[name]
end

registry.fuse = require("snowmoon.ops.fusion")

function registry.observe(hooks)
    observer = hooks
end

function registry.observe_forward(hooks)
    forward_observer = hooks
end

function registry.export(target)
    for name, operation in pairs(public) do
        target[name] = operation
    end
    return target
end

return registry
