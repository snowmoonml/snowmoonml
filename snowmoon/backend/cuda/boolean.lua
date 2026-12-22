-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")

local boolean = {}
local codes = { isfinite = 0, isnan = 1, isinf = 2 }

local function metadata(args, entries, capacity, ...)
    if entries <= capacity then
        compiler.pack_metadata(args.inline_metadata, ...)
        return
    end
    local storage = compiler.metadata(...)
    args.metadata = storage
    return storage
end

function boolean.predicate(name)
    return function(output, _, inputs)
        if output.count == 0 then return end
        local input = inputs[1]
        local args = ffi.new("sm_predicate[1]")
        local params = args[0]
        params.output, params.input = output.buffer.data, input.buffer.data + input.offset
        params.count, params.rank = output.count, #input.shape
        params.input_type, params.operation = dtype.resolve(input.buffer.dtype).copy_code, codes[name]
        local storage = metadata(params, 2 * #input.shape, 16, input.shape, input.strides)
        compiler.enqueue("sm_predicate_kernel", output.count, args, output, { input, storage })
    end
end

function boolean.reduce(all)
    return function(output, plan, inputs)
        if output.count == 0 then return end
        local input = inputs[1]
        local args = ffi.new("sm_boolean_reduce[1]")
        local params = args[0]
        params.output = output.buffer.data
        if input.count > 0 then params.input = input.buffer.data + input.offset end
        params.count, params.rank = output.count, #plan.shape
        params.reduction_count, params.reduction_rank = plan.reduction_count, #plan.reduction_shape
        params.input_type, params.all = dtype.resolve(input.buffer.dtype).copy_code, all and 1 or 0
        local storage = metadata(params, 2 * (#plan.shape + #plan.reduction_shape), 32,
            plan.shape, plan.output_strides, plan.reduction_shape, plan.reduction_strides)
        compiler.enqueue("sm_boolean_reduce_kernel", output.count * compiler.block_threads, args, output, { input, storage })
    end
end

return boolean
