local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local softmax = {}
local float32 = dtype.resolve("float32")

function softmax.forward(output, plan, inputs)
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

local function row_arguments(output, plan, input)
    return ffi.new("sm_softmax_rows[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        weights = plan.weights, stats = plan.stats,
        rows = output.count / plan.width, width = plan.width, divisor = plan.divisor or 1,
        dropout_seed = plan.seed or 0, dropout_threshold = plan.threshold or 0, dropout_scale = plan.scale or 1,
    }})
end

function softmax.forward_rows(output, plan, inputs)
    local rows = output.count / plan.width
    local kernel = plan.width <= 128 and "sm_softmax_rows_forward" or "sm_softmax_wide_forward"
    if plan.divisor then
        plan.stats = memory.allocate(2 * rows, float32, "cuda")
        kernel = plan.seed and "sm_causal_softmax_dropout_forward" or "sm_causal_softmax_forward"
    else
        plan.weights = memory.allocate(output.count + 2 * rows, float32, "cuda")
        plan.stats = plan.weights + output.count
    end
    compiler.enqueue(kernel, rows * 32, row_arguments(output, plan, inputs[1]),
        output, { inputs, plan })
end

function softmax.backward_rows(output, plan, input, gradient)
    local args = row_arguments(output, plan, input)
    local params = args[0]
    params.gradient = gradient.buffer.data + gradient.offset
    params.rank = #gradient.shape
    for axis, extent in ipairs(gradient.shape) do
        params.shape[axis - 1] = extent
        params.strides[axis - 1] = gradient.strides[axis]
    end
    local kernel = plan.width <= 128 and "sm_softmax_rows_backward" or "sm_softmax_wide_backward"
    if plan.divisor then
        kernel = plan.seed and "sm_causal_softmax_dropout_backward" or "sm_causal_softmax_backward"
    end
    compiler.enqueue(kernel, (output.count / plan.width) * 32, args,
        output, { input, gradient, plan })
end

return softmax
