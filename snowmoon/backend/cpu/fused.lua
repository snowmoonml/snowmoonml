-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.elementwise")
local dtype = require("snowmoon.core.dtype")

return function(program, input_count)
    local lines = {
        "return function(read, round, ops)",
        "return function(output, shape, inputs, strides)",
        "local data = output.buffer.data",
        "for i = 0, output.count - 1 do",
    }
    for index = 1, input_count do
        lines[#lines + 1] = ("local a%d = read(inputs[%d], strides[%d], shape, i)"):format(index, index, index)
    end
    local operations = {}
    for index, step in ipairs(program) do
        local args = {}
        for slot, operand in ipairs(step.operands) do
            args[slot] = operand.input and "a" .. operand.input or "v" .. operand.step
        end
        operations[index] = step.operation
        local expression = ("ops[%d](%s)"):format(index, table.concat(args, ", "))
        if index < #program then
            lines[#lines + 1] = ("local v%d = round(%s)"):format(index, expression)
        else
            lines[#lines + 1] = "data[i] = " .. expression
        end
    end
    lines[#lines + 1] = "end end end"
    -- Only the trusted template and numerical operand indices form the source.
    local load = assert(loadstring(table.concat(lines, "\n"), "=Snowmoon pointwise fusion"))
    return load()(cpu.read, dtype.scalar, operations)
end
