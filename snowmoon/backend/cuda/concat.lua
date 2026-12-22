-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local status = require("snowmoon.backend.cuda.index_check")
local memory = require("snowmoon.core.memory")

local function copy_segment(output, input, segment, target, invalid)
    local from = input.buffer.data + input.offset
    local to = output.buffer.data + segment.offset
    if segment.contiguous then
        memory.copy(to, "cuda", from, "cuda", input.count * target.bytes, input)
        return
    end

    local args = ffi.new("sm_concat_copy[1]")
    local parameters = args[0]
    parameters.output, parameters.input = to, from
    parameters.count, parameters.rank = input.count, #input.shape
    parameters.source_type, parameters.target_type = dtype.resolve(input.buffer.dtype).copy_code, target.copy_code
    parameters.invalid = invalid
    local metadata
    if #input.shape <= 8 then
        compiler.pack_metadata(parameters.inline_metadata, input.shape, input.strides, output.strides)
    else
        metadata = compiler.metadata(input.shape, input.strides, output.strides)
        parameters.metadata = metadata
    end
    compiler.enqueue("sm_concat_copy_kernel", input.count, args, output, { input, metadata, invalid })
end

return function(output, plan, inputs)
    local target = dtype.resolve(output.buffer.dtype)
    local invalid
    if plan.checked_integer_cast and output.count > 0 then invalid = status.allocate_status() end
    for slot, input in ipairs(inputs) do
        if input.count > 0 then copy_segment(output, input, plan.segments[slot], target, invalid) end
    end
    status.verify(invalid, "concat", plan.checked_integer_cast)
end
