-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

local cpu = {}
local scalar_type = ffi.typeof("float[1]")

function cpu.run(input, output, batches, n, name)
    local source = input.buffer.data
    local source_offset = input.offset
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 0, n * n - 1 do
            local value = source[base + index]
            if value ~= value or value == math.huge or value == -math.huge then return false end
        end
    end
    local destination = output.buffer.data
    local destination_offset = output.offset
    local narrow = input.buffer.dtype == "float32"
    local scratch = narrow and scalar_type() or nil
    local function rounded(value)
        if not scratch then return value end
        scratch[0] = value
        return scratch[0]
    end
    local lower = {}
    for batch = 0, batches - 1 do
        local base = source_offset + batch * n * n
        for index = 1, n * n do lower[index] = 0 end
        for column = 0, n - 1 do
            local diagonal = source[base + column * n + column]
            for previous = 0, column - 1 do
                local value = lower[column * n + previous + 1]
                diagonal = rounded(rounded(diagonal) - rounded(value * value))
            end
            assert(diagonal > 0, name .. " requires a positive-definite matrix")
            local root = rounded(math.sqrt(diagonal))
            lower[column * n + column + 1] = root
            for row = column + 1, n - 1 do
                local value = source[base + row * n + column]
                for previous = 0, column - 1 do
                    value = rounded(rounded(value) - rounded(lower[row * n + previous + 1]
                        * lower[column * n + previous + 1]))
                end
                lower[row * n + column + 1] = rounded(value / root)
            end
        end
        local out_base = destination_offset + batch * n * n
        for index = 0, n * n - 1 do destination[out_base + index] = lower[index + 1] end
    end
    return true
end

return cpu
