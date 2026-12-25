-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")
ffi.cdef[[double log1p(double x);]]
local float32 = ffi.typeof("float[1]")
local bfloat16 = dtype.resolve("bfloat16")

local function score_at(data, bits, index)
    if bits then return bfloat16.decode(bits[index]) end
    return data[index]
end

local cpu = {}

local function row_log_norm(scores, bits, base, classes, scratch)
    local maximum = score_at(scores, bits, base)
    for column = 1, classes - 1 do
        local value = score_at(scores, bits, base + column)
        if value > maximum then maximum = value end
    end
    local count, tail = 0, 0
    for column = 0, classes - 1 do
        scratch[0] = score_at(scores, bits, base + column) - maximum
        local shifted = scratch[0]
        if shifted == 0 then
            count = count + 1
        else
            scratch[0] = math.exp(shifted)
            tail = tail + scratch[0]
            scratch[0] = scratch[0]
        end
    end
    scratch[0] = count
    local count32 = scratch[0]
    scratch[0] = tail
    local tail32 = scratch[0]
    scratch[0] = tail32 / count32
    local ratio = scratch[0]
    scratch[0] = math.log(count32)
    local log_count = scratch[0]
    scratch[0] = log_count + ffi.C.log1p(ratio)
    return scratch[0], maximum, count32, tail32
end

local function label_at(labels, row)
    local label = labels.buffer.data[labels.offset + row * labels.strides[1]]
    if type(label) ~= "number" then label = tonumber(label) end
    return label
end

function cpu.forward(output, plan, inputs)
    local scores, labels = inputs[1], inputs[2]
    local rows = output.count
    if rows == 0 then return end
    local classes = scores.count / rows
    assert(classes >= 1 and classes % 1 == 0, "cross_entropy logits must have a positive class count")
    local scratch = ffi.new(float32)
    local bits = scores.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", scores.buffer.data) or nil
    for row = 0, rows - 1 do
        local label = label_at(labels, row)
        if label < 1 or label > classes or label % 1 ~= 0 then
            error("cross_entropy target class out of range", 0)
        end
        local base = scores.offset + row * scores.strides[1]
        local log_norm, maximum = row_log_norm(scores.buffer.data, bits, base, classes, scratch)
        scratch[0] = score_at(scores.buffer.data, bits, base + label - 1) - maximum
        output.buffer.data[output.offset + row] = log_norm - scratch[0]
    end
end

function cpu.backward(output, plan, gradient, original, labels)
    local rows = gradient.count
    if rows == 0 then return end
    local classes = original.count / rows
    assert(classes >= 1 and classes % 1 == 0, "cross_entropy logits must have a positive class count")
    local scratch = ffi.new(float32)
    local original_bits = original.buffer.dtype == "bfloat16"
        and ffi.cast("uint16_t *", original.buffer.data) or nil
    for row = 0, rows - 1 do
        local label = label_at(labels, row)
        if label < 1 or label > classes or label % 1 ~= 0 then
            error("cross_entropy target class out of range", 0)
        end
        local base = original.offset + row * original.strides[1]
        local _, maximum, count32, tail32 = row_log_norm(original.buffer.data, original_bits,
            base, classes, scratch)
        local total = count32 + tail32
        local upstream = gradient.buffer.data[gradient.offset + row * gradient.strides[1]]
        local target = output.offset + row * output.strides[1]
        for column = 0, classes - 1 do
            local raw = score_at(original.buffer.data, original_bits, base + column)
            local is_max = raw == maximum
            local scaled = 1
            if not is_max then
                scratch[0] = raw - maximum
                scratch[0] = math.exp(scratch[0])
                scaled = scratch[0]
            end
            local probability
            if column == label - 1 then
                if is_max then
                    -- Preserve tiny tails when subtracting one from a probability near one.
                    probability = -(count32 - 1 + tail32) / total
                else
                    probability = (scaled - total) / total
                end
            else
                probability = scaled / total
            end
            scratch[0] = upstream * probability
            output.buffer.data[target + column] = scratch[0]
        end
    end
end

return cpu
