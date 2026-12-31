-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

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
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
        input_bfloat16 = input.buffer.dtype == "bfloat16" and 1 or 0,
    }})
end

local function causal_kernel(plan, direction)
    local prefix = plan.seed and "sm_causal_softmax_dropout_" or "sm_causal_softmax_"
    local suffix = plan.width > 512 and "_1024" or plan.width > 256 and "_512" or ""
    return prefix .. direction .. suffix
end

function softmax.normalize_causal_scratch(scratch, width, divisor)
    local plan = { width = width, divisor = divisor }
    -- Each warp reads its whole row before writing. The score buffer is private to this attention call.
    compiler.enqueue(causal_kernel(plan, "forward"), (scratch.count / width) * 32,
        row_arguments(scratch, plan, scratch), scratch)
end

function softmax.normalize_cached_causal_scratch(scratch, keys, queries, offset, divisor, weights)
    local rows = scratch.count / keys
    local args = ffi.new("sm_cached_causal_softmax[1]", {{
        scores = scratch.buffer.data, weights = weights and weights.buffer.data or nil,
        rows = rows, keys = keys, queries = queries,
        offset = offset, divisor = divisor,
    }})
    local decode = weights and queries == 1 and offset == keys - 1 and keys >= 512 and keys <= 8192
        and rows <= 65535 and compiler.block_threads == 128
    local kernel = decode and "sm_cached_decode_softmax_forward" or "sm_cached_causal_softmax_forward"
    compiler.enqueue(kernel, rows * (decode and compiler.block_threads or 32), args, scratch, weights)
end

function softmax.forward_rows(output, plan, inputs)
    local rows = output.count / plan.width
    local kernel = plan.width <= 128 and "sm_softmax_rows_forward" or "sm_softmax_wide_forward"
    if plan.divisor then
        plan.stats = memory.allocate(2 * rows, float32, "cuda")
        kernel = causal_kernel(plan, "forward")
    else
        plan.weights = memory.allocate(output.count + 2 * rows, float32, "cuda")
        plan.stats = plan.weights + output.count
    end
    compiler.enqueue(kernel, rows * 32, row_arguments(output, plan, inputs[1]),
        output, { inputs, plan })
end

local function log_arguments(output, plan, input, gradient)
    return ffi.new("sm_softmax_rows[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        rows = output.count / plan.width, width = plan.width,
    }})
end

function softmax.forward_log(output, plan, inputs)
    local rows = output.count / plan.width
    local arguments = log_arguments(output, plan, inputs[1])
    compiler.enqueue("sm_log_softmax_forward", rows * 32, arguments, output, { inputs, plan })
end

function softmax.backward_log(output, plan, gradient, saved)
    local rows = output.count / plan.width
    local arguments = log_arguments(output, plan, saved, gradient)
    compiler.enqueue("sm_log_softmax_backward", rows * 32, arguments, output, { gradient, saved, plan })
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
        kernel = causal_kernel(plan, "backward")
    end
    compiler.enqueue(kernel, (output.count / plan.width) * 32, args,
        output, { input, gradient, plan })
end

return softmax
