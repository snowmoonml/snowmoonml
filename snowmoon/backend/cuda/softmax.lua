local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local metadata = compiler.metadata(plan.groups, plan.group_strides)
    local args = ffi.new("sm_softmax[1]")
    local params = args[0]
    params.output, params.input, params.metadata = output.buffer.data, input.buffer.data, metadata
    params.rows, params.rank = output.count / plan.width, #plan.groups
    params.width, params.input_stride, params.output_stride = plan.width, plan.input_stride, plan.output_stride
    params.offset = input.offset
    compiler.launch("sm_softmax_kernel", output.count / plan.width, args, metadata)
end
