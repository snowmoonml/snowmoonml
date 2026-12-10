local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local function reduce(maximum)
    return function(output, plan, inputs)
        if output.count == 0 then
            return
        end
        local input = inputs[1]
        local metadata = compiler.metadata(plan.shape, plan.output_strides, plan.reduction_shape, plan.reduction_strides)
        local args = ffi.new("sm_reduction[1]")
        local params = args[0]
        params.output, params.input, params.metadata = output.buffer.data, input.buffer.data, metadata
        params.count, params.rank = output.count, #plan.shape
        params.reduction_rank, params.reduction_count = #plan.reduction_shape, plan.reduction_count
        params.offset, params.maximum = input.offset, maximum
        compiler.launch("sm_reduce_kernel", output.count, args, metadata)
    end
end

return { sum = reduce(0), max = reduce(1) }
