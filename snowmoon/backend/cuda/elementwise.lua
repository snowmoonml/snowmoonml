local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local kernels = require("snowmoon.backend.cuda.kernels")

local cuda = {}
local function input(descriptor, state)
    if state.buffer then
        descriptor.data, descriptor.offset = state.buffer.data, state.offset
    else
        descriptor.scalar = state.scalar
    end
end

cuda.input = input

function cuda.operation(name)
    local code = assert(kernels.codes[name], "unknown CUDA operation: " .. tostring(name))
    return function(output, plan, inputs)
        if output.count == 0 then
            return
        end
        local zeros = {}
        for axis = 1, #plan.shape do
            zeros[axis] = 0
        end
        local strides = plan.input_strides
        local metadata = compiler.metadata(plan.shape, strides[1], strides[2] or zeros, strides[3] or zeros)
        local args = ffi.new("sm_pointwise[1]")
        local params = args[0]
        params.output, params.metadata = output.buffer.data, metadata
        params.count, params.rank, params.operation = output.count, #plan.shape, code
        input(params.a, inputs[1])
        if inputs[2] then input(params.b, inputs[2]) end
        if inputs[3] then input(params.c, inputs[3]) end
        compiler.launch("sm_pointwise_kernel", output.count, args, metadata)
    end
end

function cuda.copy(destination, source)
    if source.count == 0 then
        return
    end
    local metadata = compiler.metadata(destination.shape, destination.strides)
    local args = ffi.new("sm_scatter[1]", {{ destination.buffer.data, source.buffer.data + source.offset,
        metadata, source.count, #destination.shape, destination.offset, source.buffer.dtype == "bfloat16" and 1 or 0 }})
    compiler.launch("sm_scatter_kernel", source.count, args, metadata)
end

return cuda
