-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")

local unit = 2^-24
local circle = 2 * math.pi

local function normal_pair(first, second)
    local radius = math.sqrt(-2 * math.log((first + 1) * unit))
    local angle = circle * second * unit
    return radius * math.cos(angle), radius * math.sin(angle)
end

local function uniform(output, low, high, position, normal)
    local data = output.buffer.data
    for item = 0, output.count - 1, 4 do
        local a, b, c, d = prng.block_at(position + item / 4, low, high, 0, 0)
        a, b, c, d = bit.rshift(a, 8), bit.rshift(b, 8), bit.rshift(c, 8), bit.rshift(d, 8)
        if normal then
            a, b = normal_pair(a, b)
            c, d = normal_pair(c, d)
        else
            a, b, c, d = a * unit, b * unit, c * unit, d * unit
        end
        data[item] = a
        if item + 1 < output.count then data[item + 1] = b end
        if item + 2 < output.count then data[item + 2] = c end
        if item + 3 < output.count then data[item + 3] = d end
    end
end

local function random_word(counter, low, high, attempt, domain)
    local a, b = prng.block_at(counter, low, high, attempt, domain)
    return prng.counter(a, b < 0 and b + 4294967296 or b)
end

local function uniform53(counter, low, high, domain)
    return tonumber(random_word(counter, low, high, 0, domain) / 2048ULL) * 2^-53
end

local function coin(counter, low, high, p)
    local attempt = 0
    -- On equality, use another word to resolve the fractional part of the threshold.
    while p > 0 do
        local scaled = p * 4294967296
        local limit = math.floor(scaled)
        local word = tonumber(random_word(counter, low, high, attempt, 3) % 4294967296ULL)
        if word ~= limit then return word < limit end
        p, attempt = scaled - limit, attempt + 1
    end
    return false
end

local function integers(output, low, high, position, first, width)
    local data, threshold = output.buffer.data, (0ULL - width) % width
    for index = 0, output.count - 1 do
        local attempt, counter = 0, position + index
        local word = random_word(counter, low, high, attempt, 2)
        while word < threshold do
            attempt = attempt + 1
            word = random_word(counter, low, high, attempt, 2)
        end
        data[index] = first + word % width
    end
end

local function bernoulli(output, low, high, position, input)
    local data, source = output.buffer.data, input.buffer.data
    local decode = dtype.resolve(input.buffer.dtype).decode
    for index = 0, output.count - 1 do
        local p = decode(source[layout.offset(index, input.shape, input.strides, input.offset)])
        assert(p >= 0 and p <= 1, "bernoulli probabilities must be finite and in [0, 1]")
        data[index] = coin(position + index, low, high, p) and 1 or 0
    end
end

local function categorical(output, low, high, position, input, plan, samples)
    local data, source = output.buffer.data, input.buffer.data
    local decode = dtype.resolve(input.buffer.dtype).decode
    local width, stride = plan.reduction_count, plan.reduction_strides[1]
    local cdf = {}
    local error_message = "categorical weights must be finite, non-negative, and have positive total weight per distribution"
    for row = 0, output.count / samples - 1 do
        local base = layout.offset(row, plan.shape, plan.output_strides, input.offset)
        local total, last = 0, 0
        for column = 1, width do
            local weight = decode(source[base + (column - 1) * stride])
            assert(weight >= 0 and weight < math.huge, error_message)
            total = total + weight
            cdf[column] = total
            if weight > 0 then last = column end
        end
        assert(total > 0, error_message)
        for sample = 0, samples - 1 do
            local index = row * samples + sample
            local target = uniform53(position + index, low, high, 4) * total
            local first, stop = 1, last
            while first < stop do
                local middle = math.floor((first + stop) / 2)
                if cdf[middle] > target then stop = middle else first = middle + 1 end
            end
            data[index] = first
        end
    end
end

return { uniform = uniform, integers = integers, bernoulli = bernoulli, categorical = categorical }
