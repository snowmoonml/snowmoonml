-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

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

local function silu_bfloat16(kernel, output, input, gradient)
    if output.count == 0 then return end
    local args = ffi.new("sm_activation[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset, count = output.count,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
    }})
    compiler.enqueue(kernel, output.count, args, output, { input, gradient })
end

function cuda.silu_bfloat16(output, _, inputs)
    silu_bfloat16("sm_silu_bfloat16", output, inputs[1])
end

function cuda.silu_backward_bfloat16(output, input, gradient)
    silu_bfloat16("sm_silu_backward_bfloat16", output, input, gradient)
end

local function swiglu_arguments(output, gate, up, gradient, up_gradient)
    return ffi.new("sm_swiglu[1]", {{
        output = output.buffer.data,
        up_gradient = up_gradient and up_gradient.buffer.data or nil,
        gate = gate.buffer.data + gate.offset,
        up = up.buffer.data + up.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        count = output.count,
        input_bfloat16 = gate.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function cuda.swiglu_forward(output, _, inputs)
    compiler.enqueue("sm_swiglu_forward", output.count,
        swiglu_arguments(output, inputs[1], inputs[2]), output, { inputs })
end

function cuda.swiglu_backward(output, up_output, gate, up, gradient)
    compiler.enqueue("sm_swiglu_backward", output.count,
        swiglu_arguments(output, gate, up, gradient, up_output), output,
        { gate, up, gradient, up_output })
end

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

local function launch_strided(output, plan, inputs, code, boolean_mask)
    local float64 = output.buffer.dtype == "float64"
    local args = ffi.new(float64 and "sm_double_pointwise[1]" or "sm_pointwise[1]")
    local params = args[0]
    local rank, strides = #plan.shape, plan.input_strides
    params.output = output.buffer.data
    params.count, params.rank, params.operation = output.count, rank, code
    if boolean_mask and not float64 then
        params.a.data, params.a.offset = ffi.cast("const float *", inputs[1].buffer.data), inputs[1].offset
    else
        input(params.a, inputs[1])
    end
    params.boolean_mask = boolean_mask and 1 or 0
    if output.buffer.dtype == "bfloat16" then params.output_bfloat16 = 1 end
    if output.buffer.dtype == "float16" then params.output_float16 = 1 end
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
    local kernel = float64 and "sm_double_pointwise_kernel" or "sm_pointwise_kernel"
    compiler.enqueue(kernel, output.count, args, output, { inputs, metadata })
end

function cuda.operation(name)
    local code = assert(kernels.codes[name], "unknown CUDA operation: " .. tostring(name))
    return function(output, plan, inputs)
        if output.count == 0 then
            return
        end
        local rank = #plan.shape
        local boolean_mask = name == "where" and inputs[1].buffer and inputs[1].buffer.dtype == "bool"
        if output.buffer.dtype ~= "float32" then
            return launch_strided(output, plan, inputs, code, boolean_mask)
        end
        if not boolean_mask and rank >= 2 and flat_inputs(plan, inputs) then
            return launch_flat(output, inputs, code)
        end
        if not boolean_mask and rank <= 2 then
            return launch_matrix(output, plan, inputs, code)
        end
        if not boolean_mask and rank <= 4 then
            return launch_tensor(output, plan, inputs, code)
        end
        return launch_strided(output, plan, inputs, code, boolean_mask)
    end
end


local function fused_activation_arguments(output, plan, input, gradient, input_gradient)
    return ffi.new("sm_fused_activation[1]", {{
        output = output.buffer.data,
        input = input.buffer.data + input.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        input_gradient = input_gradient and input_gradient.buffer.data or nil,
        count = output.count, alpha = plan.alpha, kind = plan.kind,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

function cuda.fused_activation_forward(output, plan, inputs)
    compiler.enqueue("sm_fused_activation_forward", output.count,
        fused_activation_arguments(output, plan, inputs[1]), output, { inputs, plan })
end

function cuda.fused_activation_backward(output, plan, input, gradient)
    compiler.enqueue("sm_fused_activation_backward", output.count,
        fused_activation_arguments(output, plan, input, gradient, output), output,
        { input, gradient, plan })
end

return cuda
