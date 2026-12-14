local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
local capture = require("snowmoon.core.capture")
local datatype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")

local registry = {}
local operations, public, pointwise = {}, {}, {}
local copy = { cpu = cpu.copy, cuda = cuda.copy }
local observer

local function prepare(definition, tracing, ...)
    local count = select("#", ...)
    assert(count >= definition.arity and count <= definition.arity + (definition.parameters or 0),
        "wrong number of arguments for " .. definition.name)
    local inputs, device, dtype = {}, nil, nil
    for index = 1, definition.arity do
        local value = select(index, ...)
        local state = tensor.state(value)
        if state then
            local buffer = state.buffer
            assert(tracing or not buffer.symbolic, "symbolic tensor used outside sm.jit capture")
            assert(device == nil or device == buffer.device, "tensor devices must match")
            assert(dtype == nil or dtype == buffer.dtype, "tensor dtypes must match")
            device, dtype = buffer.device, buffer.dtype
            inputs[index] = state
        else
            assert(definition.scalars and type(value) == "number",
                definition.name .. " expects a tensor at argument " .. index)
            inputs[index] = { scalar = datatype.scalar(value), shape = {}, strides = {}, offset = 0 }
        end
    end
    assert(dtype ~= "bfloat16" or definition.bfloat16,
        definition.name .. " requires float32 tensors; use cast('float32')")
    local plan = definition.shape(inputs, select(definition.arity + 1, ...))
    return inputs, plan, device or "cpu", dtype or "float32"
end

local function tracks_inputs(arity, ...)
    if observer and observer.recording() then
        for index = 1, arity do
            if observer.requires_grad(select(index, ...)) then return true end
        end
    end
    return false
end

local function execute(definition, inplace, ...)
    local inputs, plan, device, dtype = prepare(definition, false, ...)
    local output_device = plan.device or device
    local output_dtype = plan.dtype or dtype
    local backend = device == "cuda" and device or output_device
    local forward = assert(definition.forward[backend], definition.name .. " is unavailable on " .. backend)
    local tracked = definition.forward_tracked
    if tracked and not inplace and tracks_inputs(definition.arity, ...) then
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

    local result = tensor.empty(plan.shape, output_device, output_dtype)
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
        local function run(...)
            local record = capture.current()
            if record then
                assert(not inplace, "in-place operators are unavailable inside sm.jit")
                local _, plan, device, dtype = prepare(definition, true, ...)
                local result = tensor.symbolic(plan.shape, plan.device or device, plan.dtype or dtype,
                    plan.strides, plan.count, plan.offset)
                record(name, result, ...)
                return result
            end
            if definition.reference and tracks_inputs(definition.arity, ...) then
                return definition.reference(...)
            end
            if inplace and observer then
                observer.before_write(definition.arity, ...)
            end
            local result, plan = execute(definition, inplace, ...)
            if not inplace and observer and definition.backward then
                observer.record(definition, result, plan, ...)
            end
            return result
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

function registry.call(name, ...)
    return operations[name](...)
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

function registry.export(target)
    for name, operation in pairs(public) do
        target[name] = operation
    end
    return target
end

return registry
