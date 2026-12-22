-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

local quantized = {}
local band, bor, lshift, rshift = bit.band, bit.bor, bit.lshift, bit.rshift

local function round_even(value)
    local whole = math.floor(value)
    local fraction = value - whole
    if fraction > 0.5 or (fraction == 0.5 and whole % 2 ~= 0) then return whole + 1 end
    return whole
end

function quantized.pack(input, packed, scales, plan)
    memory.zero(packed.buffer.data, "cpu", packed.count * 4)
    local data, words, factors = input.buffer.data, packed.buffer.data, scales.buffer.data
    local bits, per_word, bound = plan.bits, plan.per_word, 2^(plan.bits - 1) - 1
    local mask, stride = 2^bits - 1, input.strides[2]
    for row = 0, plan.outputs - 1 do
        local base = input.offset + row * input.strides[1]
        for group = 0, plan.groups - 1 do
            local first = group * plan.group_size
            local stop = math.min(first + plan.group_size, plan.features)
            local maximum = 0
            for column = first, stop - 1 do
                local value = math.abs(data[base + column * stride])
                assert(value < math.huge, "quantized Linear weights must be finite")
                maximum = math.max(maximum, value)
            end
            local scale
            if maximum == 0 then
                scale = 0
            else
                scale = math.max(2^-149, dtype.scalar(maximum / bound))
                if dtype.scalar(scale * bound) == math.huge then scale = dtype.scalar(scale * (1 - 2^-24)) end
                for column = first, stop - 1 do
                    local value = round_even(data[base + column * stride] / scale)
                    value = math.max(-bound, math.min(bound, value))
                    local word = row * plan.words + math.floor(column / per_word)
                    words[word] = bor(words[word], lshift(band(value, mask), (column % per_word) * bits))
                end
            end
            factors[row * plan.groups + group] = scale
        end
    end
end

local function reader(packed, plan)
    local words = packed.buffer.data
    local unit = 2^plan.bits
    local bits, per_word = plan.bits, plan.per_word
    return function(base, column)
        local word = words[base + math.floor(column / per_word)]
        local code = band(rshift(word, (column % per_word) * bits), unit - 1)
        return code >= unit / 2 and code - unit or code
    end
end

function quantized.forward(output, plan, inputs)
    local input, packed, scales = unpack(inputs)
    local read = reader(packed, plan)
    local x, factors, result = input.buffer.data, scales.buffer.data, output.buffer.data
    for sample = 0, plan.samples - 1 do
        local input_base = layout.offset(sample, plan.batch_shape, plan.batch_strides, input.offset)
        for row = 0, plan.outputs - 1 do
            local weight_base = row * plan.words
            local total = 0
            for group = 0, plan.groups - 1 do
                local first = group * plan.group_size
                local stop = math.min(first + plan.group_size, plan.features)
                local dot = 0
                for column = first, stop - 1 do
                    dot = dot + x[input_base + column * plan.input_stride] * read(weight_base, column)
                end
                total = total + dot * factors[row * plan.groups + group]
            end
            result[sample * plan.outputs + row] = total
        end
    end
end

function quantized.unpack(output, packed, scales, plan)
    local read = reader(packed, plan)
    local factors, result = scales.buffer.data, output.buffer.data
    for row = 0, plan.outputs - 1 do
        for column = 0, plan.features - 1 do
            local group = math.floor(column / plan.group_size)
            result[row * plan.features + column] = read(row * plan.words, column) * factors[row * plan.groups + group]
        end
    end
end

return quantized
