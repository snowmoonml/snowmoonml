local ffi = require("ffi")
local cast = require("snowmoon.backend.cuda.cast")
local compiler = require("snowmoon.backend.cuda.compiler")
local kernels = require("snowmoon.backend.cuda.kernels")

local cuda = { copy = cast.scatter }
local function input(descriptor, state)
    if state.buffer then
        descriptor.data, descriptor.offset = state.buffer.data, state.offset
    else
        descriptor.scalar = state.scalar
    end
end

cuda.input = input

function cuda.add_gradient_slice(destination, source)
    if destination.count == 0 then return end
    local args = ffi.new("sm_gradient_slice[1]")
    local params = args[0]
    params.destination = destination.buffer.data + destination.offset
    params.source = source.buffer.data + source.offset
    params.count, params.rank = destination.count, #destination.shape
    compiler.pack_metadata(params.shape, destination.shape)
    compiler.pack_metadata(params.destination_strides, destination.strides)
    compiler.pack_metadata(params.source_strides, source.strides)
    compiler.enqueue("sm_add_gradient_slice", destination.count, args, destination, source)
end

local function matrix_input(descriptor, state, strides, rank)
    input(descriptor.value, state)
    descriptor.row_stride = rank == 2 and strides[1] or 0
    descriptor.column_stride = strides[rank] or 0
end

local function launch_matrix(output, plan, inputs, code)
    local rank = #plan.shape
    local strides = plan.input_strides
    local args = ffi.new("sm_matrix_pointwise[1]")
    local params = args[0]
    params.output, params.count = output.buffer.data, output.count
    params.width, params.operation = plan.shape[rank] or 1, code
    matrix_input(params.a, inputs[1], strides[1], rank)
    if inputs[2] then matrix_input(params.b, inputs[2], strides[2], rank) end
    if inputs[3] then matrix_input(params.c, inputs[3], strides[3], rank) end
    compiler.enqueue("sm_matrix_pointwise_kernel", output.count, args, output, inputs)
end

local function strided_input(descriptor, state, strides, pad)
    input(descriptor.value, state)
    for axis, stride in ipairs(strides) do descriptor.strides[pad + axis - 1] = stride end
end

local function launch_tensor(output, plan, inputs, code)
    local pad = 4 - #plan.shape
    local strides = plan.input_strides
    local args = ffi.new("sm_tensor_pointwise[1]")
    local params = args[0]
    params.output, params.count, params.operation = output.buffer.data, output.count, code
    for axis = 0, 3 do params.shape[axis] = plan.shape[axis - pad + 1] or 1 end
    strided_input(params.a, inputs[1], strides[1], pad)
    if inputs[2] then strided_input(params.b, inputs[2], strides[2], pad) end
    if inputs[3] then strided_input(params.c, inputs[3], strides[3], pad) end
    compiler.enqueue("sm_tensor_pointwise_kernel", output.count, args, output, inputs)
end

local function flat_inputs(plan, inputs)
    for index, state in ipairs(inputs) do
        if state.buffer then
            local expected, strides = 1, plan.input_strides[index]
            for axis = #plan.shape, 1, -1 do
                local extent = plan.shape[axis]
                if extent > 1 and strides[axis] ~= expected then return false end
                expected = expected * extent
            end
        end
    end
    return true
end

local function launch_flat(output, inputs, code)
    local args = ffi.new("sm_flat_pointwise[1]")
    local params = args[0]
    params.output, params.count, params.operation = output.buffer.data, output.count, code
    input(params.a, inputs[1])
    if inputs[2] then input(params.b, inputs[2]) end
    if inputs[3] then input(params.c, inputs[3]) end
    compiler.enqueue("sm_flat_pointwise_kernel", output.count, args, output, inputs)
end

function cuda.operation(name)
    local code = assert(kernels.codes[name], "unknown CUDA operation: " .. tostring(name))
    return function(output, plan, inputs)
        if output.count == 0 then
            return
        end
        local rank = #plan.shape
        local boolean_mask = name == "where" and inputs[1].buffer and inputs[1].buffer.dtype == "bool"
        if not boolean_mask and rank >= 2 and flat_inputs(plan, inputs) then
            return launch_flat(output, inputs, code)
        end
        if not boolean_mask and rank <= 2 then
            return launch_matrix(output, plan, inputs, code)
        end
        if not boolean_mask and rank <= 4 then
            return launch_tensor(output, plan, inputs, code)
        end
        local strides = plan.input_strides
        local args = ffi.new("sm_pointwise[1]")
        local params = args[0]
        params.output = output.buffer.data
        params.count, params.rank, params.operation = output.count, rank, code
        if boolean_mask then
            params.boolean_mask = 1
            params.a.data, params.a.offset = ffi.cast("const float *", inputs[1].buffer.data), inputs[1].offset
        else
            input(params.a, inputs[1])
        end
        if inputs[2] then input(params.b, inputs[2]) end
        if inputs[3] then input(params.c, inputs[3]) end
        local metadata
        if rank <= 8 then
            compiler.pack_metadata(params.inline_metadata, plan.shape, unpack(strides))
        else
            local zeros = {}
            for axis = 1, rank do zeros[axis] = 0 end
            metadata = compiler.metadata(plan.shape, strides[1], strides[2] or zeros, strides[3] or zeros)
            params.metadata = metadata
        end
        compiler.enqueue("sm_pointwise_kernel", output.count, args, output, { inputs, metadata })
    end
end

return cuda
