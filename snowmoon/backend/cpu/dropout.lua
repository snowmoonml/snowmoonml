-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")

local function sample(index, seed)
    local value = bit.tobit(index + seed)
    value = bit.tobit(bit.bxor(value, bit.rshift(value, 16)) * 0x9e37)
    value = bit.tobit(bit.bxor(value, bit.rshift(value, 15)) * 0x85eb)
    return bit.bxor(value, bit.rshift(value, 16)) % 2^32
end

local function seeded(output, plan, inputs)
    local input = inputs[1]
    local contiguous = layout.is_contiguous(input)
    for index = 0, output.count - 1 do
        local offset = contiguous and input.offset + index or layout.offset(index, input.shape, input.strides, input.offset)
        output.buffer.data[index] = sample(index, plan.seed) < plan.threshold and 0
            or input.buffer.data[offset] * plan.scale
    end
end

local function philox(output, plan, inputs)
    local input = inputs[1]
    local contiguous = layout.is_contiguous(input)
    local source, destination = input.buffer.data, output.buffer.data
    local bits = {}
    for first = 0, output.count - 1, 4 do
        -- Domain 5 separates dropout masks from other draws with the same key.
        bits[1], bits[2], bits[3], bits[4] = prng.block_at(plan.position + first / 4,
            plan.key_low, plan.key_high, 0, 5)
        for index = first, math.min(first + 3, output.count - 1) do
            local offset = contiguous and input.offset + index
                or layout.offset(index, input.shape, input.strides, input.offset)
            destination[index] = bits[index - first + 1] >= plan.threshold and source[offset] * plan.scale or 0
        end
    end
end

return { seeded = seeded, philox = philox }
