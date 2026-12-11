local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local layer_norm = {}
local float32 = dtype.resolve("float32")

local function arguments(output, plan, input)
    local width, rank = plan.width, #input.shape
    return ffi.new("sm_layer_norm[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        centered = plan.centered, deviation = plan.centered + output.count,
        rows = output.count / width, width = width,
        row_stride = rank == 2 and input.strides[1] or 0,
        column_stride = input.strides[rank], epsilon = plan.epsilon,
    }})
end

function layer_norm.forward(output, plan, inputs)
    local rows = output.count / plan.width
    plan.centered = memory.allocate(output.count + rows, float32, "cuda")
    compiler.enqueue("sm_layer_norm_forward", rows * 32, arguments(output, plan, inputs[1]), output, { inputs, plan })
end

function layer_norm.backward(output, plan, gradient)
    local rows = output.count / plan.width
    compiler.enqueue("sm_layer_norm_backward", rows * 32, arguments(output, plan, gradient), output, { gradient, plan })
end

return layer_norm
