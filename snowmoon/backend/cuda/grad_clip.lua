-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

local clip = {}
local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }

local function arguments(input)
    local args = ffi.new("sm_grad_clip[1]")
    local params = args[0]
    params.input, params.count = input.buffer.data + input.offset, input.count
    params.float64 = input.buffer.dtype == "float64" and 1 or 0
    local metadata
    if not layout.is_contiguous(input) then
        params.rank = #input.shape
        if params.rank <= 8 then
            compiler.pack_metadata(params.inline_metadata, input.shape, input.strides)
        else
            metadata = compiler.metadata(input.shape, input.strides)
            params.metadata = metadata
        end
    end
    return args, metadata
end

function clip.sum_squares(inputs)
    local block_counts, total = {}, 0
    for index, input in ipairs(inputs) do
        local blocks = math.min(1024, math.ceil(input.count / 2048))
        block_counts[index], total = blocks, total + blocks
    end
    local partials = memory.allocate(total, double, "cuda")
    local offset = 0
    for index, input in ipairs(inputs) do
        local args, metadata = arguments(input)
        args[0].partials = partials + offset
        compiler.enqueue("sm_grad_norm_partials", block_counts[index] * compiler.block_threads,
            args, partials, { input, metadata })
        offset = offset + block_counts[index]
    end

    local result = memory.allocate(1, double, "cuda")
    local args = ffi.new("sm_grad_norm_finish[1]", {{ partials = partials, result = result, count = total }})
    compiler.enqueue("sm_grad_norm_finish_kernel", compiler.block_threads, args, result, partials)
    local host = ffi.new("double[1]")
    memory.copy(host, "cpu", result, "cuda", double.bytes)
    return host[0]
end

function clip.scale(input, output, factor)
    local args, metadata = arguments(input)
    args[0].output, args[0].factor = output.buffer.data + output.offset, factor
    args[0].float64 = input.buffer.dtype == "float64" and 1 or 0
    args[0].inplace = input == output and 1 or 0
    compiler.enqueue("sm_grad_clip_scale", input.count, args, output, { input, metadata })
end


function clip.clamp(input, output, limit)
    local args, metadata = arguments(input)
    args[0].output, args[0].factor = output.buffer.data + output.offset, limit
    args[0].float64 = input.buffer.dtype == "float64" and 1 or 0
    args[0].inplace = input == output and 1 or 0
    compiler.enqueue("sm_grad_clip_value", input.count, args, output, { input, metadata })
end

return clip
