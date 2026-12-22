-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")

local flag_format = { bytes = ffi.sizeof("int"), pointer = ffi.typeof("int *") }
local grad_scale = {}

function grad_scale.flag()
    local result = memory.allocate(1, flag_format, "cuda")
    memory.zero(result, "cuda", flag_format.bytes)
    return result
end

function grad_scale.unscale(value, reciprocal, invalid)
    local input = tensor.state(value)
    local result = tensor.empty(input.shape, "cuda", "float32")
    if input.count == 0 then return result end
    local output = tensor.state(result)
    local rank = #input.shape
    local args = ffi.new("sm_grad_scale[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        invalid = invalid, count = input.count, rank = rank, reciprocal = reciprocal,
    }})
    local metadata
    if rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, input.shape, input.strides)
    else
        metadata = compiler.metadata(input.shape, input.strides)
        args[0].metadata = metadata
    end
    compiler.enqueue("sm_unscale_grad_kernel", input.count, args, output, { input, invalid, metadata })
    return result
end

function grad_scale.finite(invalid)
    local host = ffi.new("int[1]")
    memory.copy(host, "cpu", invalid, "cuda", flag_format.bytes)
    return host[0] == 0
end

return grad_scale
