-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local elementwise = require("snowmoon.backend.cpu.elementwise")
local layout = require("snowmoon.core.layout")

ffi.cdef "double log1p(double x);"
local log1p = ffi.C.log1p
local binary_cross_entropy = {}

local function reader(input, shape, strides, count)
    if not input.buffer then
        local scalar = input.scalar
        return function() return scalar end
    end
    if input.count == count and layout.is_contiguous(input) then
        local data = input.buffer.data + input.offset
        return function(index) return data[index] end
    end
    return function(index) return elementwise.read(input, strides, shape, index) end
end

local function readers(plan, inputs, count)
    local shape, strides = plan.shape, plan.input_strides
    return reader(inputs[1], shape, strides[1], count), reader(inputs[2], shape, strides[2], count),
        reader(inputs[3], shape, strides[3], count), reader(inputs[4], shape, strides[4], count)
end

function binary_cross_entropy.forward(output, plan, inputs)
    if output.count == 0 then return end
    local logit, target, weight, positive = readers(plan, inputs, output.count)
    local data = output.buffer.data
    for index = 0, output.count - 1 do
        local x, y, w, p = logit(index), target(index), weight(index), positive(index)
        local negative, positive_term = w * (1 - y), w * p * y
        local dominant = x >= 0 and negative or positive_term
        local magnitude = math.abs(x)
        -- Keep the small correct-class term through saturation and apply weights before rounding.
        local linear = dominant == 0 and 0 or dominant * magnitude
        data[index] = linear + (negative + positive_term) * log1p(math.exp(-magnitude))
    end
end

function binary_cross_entropy.backward(plan, upstream, logits_gradient, targets_gradient)
    if upstream.count == 0 then return end
    local logit, target, weight, positive = readers(plan, plan.inputs, upstream.count)
    local gradient = reader(upstream, plan.shape, upstream.strides, upstream.count)
    local dx = logits_gradient and logits_gradient.buffer.data
    local dy = targets_gradient and targets_gradient.buffer.data
    for index = 0, upstream.count - 1 do
        local x, w, p, g = logit(index), weight(index), positive(index), gradient(index)
        local tail = math.exp(-math.abs(x))
        if dx then
            local y = target(index)
            local negative, positive_term = 1 - y, p * y
            local numerator = x >= 0 and (negative - positive_term * tail) or (negative * tail - positive_term)
            dx[index] = g * w * numerator / (1 + tail)
        end
        if dy then
            local linear = x >= 0 and -x or (p == 0 and 0 or -p * x)
            dy[index] = g * w * (linear + (p - 1) * log1p(tail))
        end
    end
end

return binary_cross_entropy
