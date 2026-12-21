local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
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
local copy = { cpu = cpu.copy, cuda = cuda.copy }
local observer
local forward_observer

local function autocast_arguments(definition, arity, ...)
    local target
    for index = 1, arity do
        local state = tensor.state(select(index, ...))
        if state and state.buffer.device == "cuda" and state.buffer.dtype == "bfloat16" then
            if not definition.bfloat16 then target = "float32"
            elseif definition.autocast_matmul and precision.get("matmul") == "bfloat16" then target = "bfloat16" end
            break
        end
    end
    if not target then return ... end
    local arguments = { ... }
    local source = target == "bfloat16" and "float32" or "bfloat16"
    for index = 1, arity do
        local state = tensor.state(arguments[index])
        if state and state.buffer.device == "cuda" and state.buffer.dtype == source then
            assert(index ~= definition.index_argument, "indices must be integer tensors")
            arguments[index] = operations.cast(arguments[index], target)
        end
    end
    return unpack(arguments, 1, select("#", ...))
end

local function prepare(definition, arity, tracing, ...)
    local count = select("#", ...)
    assert(arity > 0 and count >= arity and count <= arity + (definition.parameters or 0),
        "wrong number of arguments for " .. definition.name)
    local inputs, device, dtype = {}, nil, nil
    local check_replay = replay.current()
    for index = 1, arity do
        local value = select(index, ...)
        local state = tensor.state(value)
        if state then
            if check_replay then check_replay(value) end
            local buffer = state.buffer
            assert(tracing or not buffer.symbolic, "symbolic tensor used outside sm.jit capture")
            assert(device == nil or device == buffer.device, "tensor devices must match")
            device = buffer.device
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
            inputs[index] = { scalar = datatype.scalar(value), shape = {}, strides = {}, offset = 0 }
        end
    end
    assert(dtype ~= "bfloat16" or definition.bfloat16,
        definition.name .. " requires float32 tensors; use cast('float32')")
    assert(not datatype.is_integer(dtype) or definition.integer,
        definition.name .. " does not support integer tensors")
    local plan = definition.shape(inputs, select(arity + 1, ...))
    return inputs, plan, device or "cpu", dtype or "float32"
end

local function tracks_inputs(arity, ...)
    if observer and observer.recording() then
        for index = 1, arity do
            if observer.tracks((select(index, ...))) then return true end
        end
    end
    return false
end

local function execute(definition, arity, inplace, ...)
    local inputs, plan, device, dtype = prepare(definition, arity, false, ...)
    if definition.autocast_output and device == "cuda" and precision.get("autocast") == "bfloat16"
        and definition.autocast_output(plan) then
        plan.dtype = "bfloat16"
    end
    local output_device = plan.device or device
    local output_dtype = plan.dtype or dtype
    local backend = device == "cuda" and device or output_device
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
        local function apply(...)
            local arity = definition.variadic and (select("#", ...) - definition.parameters) or definition.arity
            local record = capture.current()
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
            local result, plan = execute(definition, arity, inplace, ...)
            if not inplace and observer and definition.backward then
                observer.record(definition, arity, result, plan, ...)
            end
            if not inplace and forward_observer and forward_observer.active() then
                forward_observer.record(definition, arity, result, plan, ...)
            end
            return result
        end
        local function run(...)
            if not inplace and not capture.current() and precision.get("autocast") == "bfloat16" then
                local arity = definition.variadic and (select("#", ...) - definition.parameters) or definition.arity
                return apply(autocast_arguments(definition, arity, ...))
            end
            return apply(...)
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

function registry.higher_order()
    return (observer and observer.higher_order()) or registry.forward_active()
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
        if layout.is_contiguous(target) then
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
