local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local layout = require("snowmoon.core.layout")

local function reduce_contiguous(output, plan, inputs, maximum)
    local input = inputs[1]
    local axis = plan.axis
    local output_stride = axis and #input.shape == 2 and input.strides[3 - axis] or 0
    local reduction_stride = axis and input.strides[axis] or 1
    local args = ffi.new("sm_contiguous_reduction[1]", {{
        output = output.buffer.data,
        input = input.count > 0 and input.buffer.data + input.offset or nil,
        count = output.count, reduction_count = plan.reduction_count,
        output_stride = output_stride, reduction_stride = reduction_stride, maximum = maximum,
    }})
    compiler.enqueue("sm_reduce_contiguous_kernel", output.count, args, output, inputs)
end

local function reduce(maximum)
    return function(output, plan, inputs)
        if output.count == 0 then
            return
        end
        local input = inputs[1]
        local rank = #input.shape
        if rank >= 1 and rank <= 2 and layout.is_contiguous(input) then
            return reduce_contiguous(output, plan, inputs, maximum)
        end
        local args = ffi.new("sm_reduction[1]")
        local params = args[0]
        params.output, params.input = output.buffer.data, input.buffer.data
        params.count, params.rank = output.count, #plan.shape
        params.reduction_rank, params.reduction_count = #plan.reduction_shape, plan.reduction_count
        params.offset, params.maximum = input.offset, maximum
        if rank >= 3 and rank <= 4 then
            compiler.pack_metadata(params.inline_metadata, plan.shape, plan.output_strides,
                plan.reduction_shape, plan.reduction_strides)
            return compiler.enqueue("sm_reduce_kernel", output.count, args, output, inputs)
        end
        local metadata = compiler.metadata(plan.shape, plan.output_strides, plan.reduction_shape, plan.reduction_strides)
        params.metadata = metadata
        compiler.launch("sm_reduce_kernel", output.count, args, metadata)
    end
end

return { sum = reduce(0), max = reduce(1) }
