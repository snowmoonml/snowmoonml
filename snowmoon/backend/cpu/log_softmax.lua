-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local float32 = ffi.typeof("float[1]")

local cpu = {}

local function row_max(source, offset, width)
    local maximum = source[offset]
    for column = 1, width - 1 do
        local value = source[offset + column]
        if value > maximum then maximum = value end
    end
    return maximum
end

local function row_log_norm(source, offset, width, maximum, scratch)
    local sum = 0
    for column = 0, width - 1 do
        scratch[0] = source[offset + column] - maximum
        scratch[0] = math.exp(scratch[0])
        sum = sum + scratch[0]
    end
    scratch[0] = sum
    scratch[0] = math.log(scratch[0])
    return scratch[0]
end

function cpu.forward(output, plan, inputs)
    local input = inputs[1]
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = input.buffer.data
    local destination = output.buffer.data
    local source_offset = input.offset
    local destination_offset = output.offset
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local target_base = destination_offset + row * width
        local maximum = row_max(source, source_base, width)
        local log_norm = row_log_norm(source, source_base, width, maximum, scratch)
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - maximum
            destination[target_base + column] = scratch[0] - log_norm
        end
    end
end

function cpu.backward(output, plan, gradient, original)
    local width = plan.width
    local rows = output.count / width
    if rows == 0 then return end
    local source = original.buffer.data
    local grad = gradient.buffer.data
    local destination = output.buffer.data
    local source_offset = original.offset
    local grad_offset = gradient.offset
    local destination_offset = output.offset
    local scratch = ffi.new(float32)
    for row = 0, rows - 1 do
        local source_base = source_offset + row * width
        local grad_base = grad_offset + row * width
        local target_base = destination_offset + row * width
        local maximum = row_max(source, source_base, width)
        local log_norm = row_log_norm(source, source_base, width, maximum, scratch)
        local gradient_sum = 0
        for column = 0, width - 1 do gradient_sum = gradient_sum + grad[grad_base + column] end
        scratch[0] = gradient_sum
        local total = scratch[0]
        for column = 0, width - 1 do
            scratch[0] = source[source_base + column] - maximum
            scratch[0] = scratch[0] - log_norm
            scratch[0] = math.exp(scratch[0])
            local probability = scratch[0]
            scratch[0] = probability * total
            destination[target_base + column] = grad[grad_base + column] - scratch[0]
        end
    end
end

return cpu
