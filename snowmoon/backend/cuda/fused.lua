-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local elementwise = require("snowmoon.backend.cuda.elementwise")
local kernels = require("snowmoon.backend.cuda.kernels")

local fused = {}
local name = "sm_fused_pointwise_kernel"
local cached = setmetatable({}, { __mode = "v" })

function fused.source(program, input_count)
    assert(input_count <= kernels.max_fused_inputs, "too many inputs for a fused CUDA kernel")
    local lines = {
        kernels.pointwise_preamble,
        'extern "C" __global__ void ' .. name .. '(sm_fused_pointwise args) {',
        "const sm_index *shape = args.metadata; const sm_index rank = args.rank;",
        "SM_GRID_LOOP(i, args.count) {",
    }
    for index = 1, input_count do
        lines[#lines + 1] = ("const float a%d = read(args.inputs[%d], shape, shape + %d * rank, rank, i);")
            :format(index, index - 1, index)
    end
    for index, step in ipairs(program) do
        local args = {}
        for slot, operand in ipairs(step.operands) do
            args[slot] = operand.input and "a" .. operand.input or "v" .. operand.step
        end
        local expression
        if step.name == "where" then
            expression = ("%s != 0 ? %s : %s"):format(args[1], args[2], args[3])
        else
            local code = assert(kernels.codes[step.name], "unknown CUDA pointwise operation")
            expression = ("calculate(%d, %s, %s)"):format(code, args[1], args[2] or "0")
        end
        lines[#lines + 1] = ("const float v%d = %s;"):format(index, expression)
    end
    lines[#lines + 1] = ("args.output[i] = v%d;\n}\n}"):format(#program)
    return table.concat(lines, "\n")
end

function fused.compile(program, input_count)
    local source = fused.source(program, input_count)
    local kernel
    return function(output, shape, inputs, strides)
        if output.count == 0 then return end
        kernel = kernel or cached[source]
        if not kernel then
            kernel = compiler.specialize(name, source)
            cached[source] = kernel
        end

        local args = ffi.new("sm_fused_pointwise[1]")
        local params = args[0]
        local zeros, metadata_arrays = {}, { shape }
        for axis = 1, #shape do zeros[axis] = 0 end
        for index = 1, input_count do
            elementwise.input(params.inputs[index - 1], inputs[index])
            metadata_arrays[index + 1] = strides[index] or zeros
        end
        local metadata = compiler.metadata(unpack(metadata_arrays))
        params.output, params.metadata = output.buffer.data, metadata
        params.count, params.rank = output.count, #shape
        kernel(output.count, args, metadata)
    end
end

return fused
