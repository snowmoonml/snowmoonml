-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local storage = require("snowmoon.core.storage")

local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }
local tile_rows = 128

local function sum_all(output, input)
    local blocks = math.min(1024, math.ceil(input.count / 4096))
    local partials = memory.allocate(blocks, double, "cuda")
    local args = ffi.new("sm_sum_all[1]", {{ output = output.buffer.data, input = input.buffer.data + input.offset,
        partials = partials, count = input.count, blocks = blocks }})
    local keepalive = { input, partials }
    compiler.enqueue("sm_sum_all_partials", blocks * compiler.block_threads, args, output, keepalive)
    compiler.enqueue("sm_sum_all_finish", 1, args, output, keepalive)
end

local function sum_columns(output, input)
    local rows, columns = input.shape[1], input.shape[2]
    local row_tiles, column_tiles = math.ceil(rows / tile_rows), math.ceil(columns / 32)
    local partials = memory.allocate(row_tiles * columns, double, "cuda")
    local args = ffi.new("sm_column_sum[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset, partials = partials,
        rows = rows, columns = columns, row_tiles = row_tiles, column_tiles = column_tiles, tile_rows = tile_rows,
    }})
    local keepalive = { input, partials }
    compiler.enqueue("sm_column_sum_partials", row_tiles * column_tiles * 128, args, output, keepalive)
    compiler.enqueue("sm_column_sum_finish", columns, args, output, keepalive)
end

local function reduce_contiguous(output, plan, inputs, maximum)
    local input = inputs[1]
    local axis = plan.axis
    if maximum == 0 and axis == 1 and #input.shape == 2
        and plan.reduction_count >= 512 and output.count >= 32 then
        return sum_columns(output, input)
    end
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
        if maximum == 0 and plan.axis == nil and not plan.axes and input.count >= 4096 and layout.is_contiguous(input) then
            return sum_all(output, input)
        end
        if rank >= 1 and rank <= 2 and not plan.axes and layout.is_contiguous(input) then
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

local function launch_typed(kernel, args, params, output, plan, inputs)
    local input = inputs[1]
    local shape = plan.slice_shape or plan.shape
    local count = plan.slices or output.count
    params.output, params.input = output.buffer.data, input.buffer.data
    params.count, params.rank = count, #shape
    params.reduction_rank, params.reduction_count = #plan.reduction_shape, plan.reduction_count
    params.offset = input.offset
    params.input_type = dtype.resolve(input.buffer.dtype).copy_code
    params.output_type = dtype.resolve(output.buffer.dtype).copy_code
    if #shape + #plan.reduction_shape <= 8 then
        compiler.pack_metadata(params.inline_metadata, shape, plan.output_strides,
            plan.reduction_shape, plan.reduction_strides)
        return compiler.enqueue(kernel, count, args, output, inputs)
    end
    local metadata = compiler.metadata(shape, plan.output_strides, plan.reduction_shape, plan.reduction_strides)
    params.metadata = metadata
    compiler.launch(kernel, count, args, metadata)
end

local function reduce_typed(kernel)
    return function(output, plan, inputs)
        if output.count == 0 then return end
        local args = ffi.new("sm_typed_reduction[1]")
        args[0].minimum, args[0].indices = plan.minimum and 1 or 0, plan.indices and 1 or 0
        launch_typed(kernel, args, args[0], output, plan, inputs)
    end
end

local function statistics(output, plan, inputs)
    if output.count == 0 then return end
    local args = ffi.new("sm_statistical_reduction[1]")
    local params = args[0]
    params.divisor = plan.divisor
    params.standard_deviation = plan.standard_deviation and 1 or 0
    local gradient = inputs[2]
    if gradient then
        params.gradient = gradient.buffer.data + gradient.offset
        params.inner = plan.inner
    end
    launch_typed("sm_statistics_kernel", args, params.reduction, output, plan, inputs)
end

local function cumsum(output, plan, inputs)
    if output.count == 0 then return end
    local args = ffi.new("sm_cumulative_sum[1]")
    local params = args[0]
    params.inner, params.reverse = plan.inner, plan.reverse and 1 or 0
    launch_typed("sm_cumsum_kernel", args, params.reduction, output, plan, inputs)
end

local function mul_sum(output, plan, inputs)
    local gradient, operand = inputs[1], inputs[2]
    local axis, strides = plan.axis, plan.operand_strides
    local args = ffi.new("sm_mul_sum[1]", {{
        output = output.buffer.data,
        gradient = gradient.buffer.data + gradient.offset,
        operand = operand.buffer.data + operand.offset,
        count = output.count, extent = gradient.shape[axis],
        gradient_output_stride = gradient.strides[3 - axis],
        gradient_reduce_stride = gradient.strides[axis],
        operand_output_stride = strides[3 - axis],
        operand_reduce_stride = strides[axis],
    }})
    compiler.enqueue("sm_mul_sum_kernel", output.count, args, output, inputs)
end

local sum_float = reduce(0)
local sum_double = reduce_typed("sm_double_sum_kernel")
local max_float = reduce(1)
local serial_extreme = reduce_typed("sm_extreme_kernel")
local function extreme(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    if plan.indices and not plan.minimum
        and (input.buffer.dtype == "float32" or input.buffer.dtype == "bfloat16")
        and plan.reduction_count >= 512 and (plan.axis == nil or plan.axis == #input.shape)
        and layout.is_contiguous(input) then
        local args = ffi.new("sm_typed_reduction[1]", {{
            input = input.buffer.data, output = output.buffer.data, offset = input.offset,
            count = output.count, reduction_count = plan.reduction_count,
            input_type = dtype.resolve(input.buffer.dtype).copy_code,
            output_type = dtype.resolve(output.buffer.dtype).copy_code,
        }})
        compiler.enqueue("sm_argmax_contiguous", output.count * compiler.block_threads, args, output, inputs)
    else
        serial_extreme(output, plan, inputs)
    end
    if plan.indices then storage.record_index_bounds(output.buffer, 1, plan.reduction_count) end
end

return {
    sum = function(output, plan, inputs)
        if output.buffer.dtype == "float64" then return sum_double(output, plan, inputs) end
        return sum_float(output, plan, inputs)
    end,
    mean = reduce_typed("sm_mean_kernel"),
    max = function(output, plan, inputs)
        if inputs[1].buffer.dtype == "float32" then return max_float(output, plan, inputs) end
        return extreme(output, plan, inputs)
    end,
    extreme = extreme, statistics = statistics, cumsum = cumsum, mul_sum = mul_sum,
}
