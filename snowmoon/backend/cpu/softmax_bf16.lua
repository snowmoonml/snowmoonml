-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local bfloat16 = dtype.resolve("bfloat16")
local scalar_type = ffi.typeof("float[1]")
local softmax = {}

local function row_weights(source, source_base, width, scratch, weights)
    local maximum = -math.huge
    for column = 0, width - 1 do
        local value = bfloat16.decode(source[source_base + column])
        maximum = (maximum ~= maximum or maximum >= value) and maximum or value
    end
    local sum = 0
    for column = 0, width - 1 do
        scratch[0] = bfloat16.decode(source[source_base + column]) - maximum
        local value = math.exp(scratch[0])
        scratch[0] = value
        weights[column] = scratch[0]
        sum = sum + weights[column]
    end
    scratch[0] = sum
    return scratch[0], weights
end

function softmax.forward(output, plan, inputs)
    local input = inputs[1]
    local width, rows = plan.width, plan.rows
    if rows == 0 then return end
    local source = ffi.cast("uint16_t *", input.buffer.data)
    local destination = ffi.cast("uint16_t *", output.buffer.data)
    local source_offset, destination_offset = input.offset, output.offset
    local scratch = scalar_type()
    local weights = ffi.new("float[?]", width)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        local denominator = row_weights(source, source_base, width, scratch, weights)
        for column = 0, width - 1 do
            scratch[0] = weights[column] / denominator
            destination[target_base + column] = bfloat16.encode(scratch[0])
        end
    end
end

function softmax.backward(output, plan, original, gradient)
    local width, rows = plan.width, plan.rows
    if rows == 0 then return end
    local source = ffi.cast("uint16_t *", original.buffer.data)
    local destination = output.buffer.data
    local grad = gradient.buffer.data
    local source_offset = original.offset
    local gradient_offset, destination_offset = gradient.offset, output.offset
    local scratch = scalar_type()
    local weights = ffi.new("float[?]", width)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local gradient_base = gradient_offset + row * width
        local target_base = destination_offset + row * width
        local denominator = row_weights(source, source_base, width, scratch, weights)
        for column = 0, width - 1 do
            scratch[0] = weights[column] / denominator
            weights[column] = scratch[0]
        end
        local total = 0
        for column = 0, width - 1 do
            scratch[0] = grad[gradient_base + column] * weights[column]
            total = total + scratch[0]
        end
        scratch[0] = total
        local dot = scratch[0]
        for column = 0, width - 1 do
            scratch[0] = grad[gradient_base + column] - dot
            local difference = scratch[0]
            scratch[0] = weights[column] * difference
            destination[target_base + column] = scratch[0]
        end
    end
end

return softmax
