-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, requires_grad = tracked == true })
    end

    local maximum = sm.nn.MaxPool2d(2, { stride = 1 })
    local average = sm.nn.AvgPool2d(2, { stride = 1 })
    local input = tensor({ 5, 5, 1, 5, 2, 4 }, { 1, 2, 3, 1 }, true)
    local output = maximum(input)
    check.tensor(output:to("cpu"), { 1, 1, 2, 1 }, { 5, 5 })
    output:sum():backward()
    check.tensor(input.grad:to("cpu"), { 1, 2, 3, 1 }, { 1, 1, 0, 0, 0, 0 })

    local overlap = tensor({ 1, 8, 2, 4, 3, 5 }, { 1, 2, 3, 1 }, true)
    maximum(overlap):sum():backward()
    check.tensor(overlap.grad:to("cpu"), { 1, 2, 3, 1 }, { 0, 2, 0, 0, 0, 0 })
    overlap:zero_grad()
    average(overlap):sum():backward()
    check.tensor(overlap.grad:to("cpu"), { 1, 2, 3, 1 }, { 0.25, 0.5, 0.25, 0.25, 0.5, 0.25 })

    local padded_max = sm.nn.MaxPool2d(2, { stride = 1, padding = 1 })
    local negative = tensor({ -math.huge }, { 1, 1, 1, 1 }, true)
    local padded = padded_max(negative)
    check.tensor(padded:to("cpu"), { 1, 2, 2, 1 }, { -math.huge, -math.huge, -math.huge, -math.huge })
    padded:backward(tensor({ 1, 1, 1, 1 }, { 1, 2, 2, 1 }))
    check.tensor(negative.grad:to("cpu"), { 1, 1, 1, 1 }, { 4 })

    local pixel = tensor({ 8 }, { 1, 1, 1, 1 }, true)
    for _, include in ipairs({ true, false }) do
        pixel:zero_grad()
        local layer = sm.nn.AvgPool2d(2, { stride = 1, padding = 1, count_include_pad = include })
        local pooled = layer(pixel)
        local expected = include and 2 or 8
        check.tensor(pooled:to("cpu"), { 1, 2, 2, 1 }, { expected, expected, expected, expected })
        pooled:sum():backward()
        check.tensor(pixel.grad:to("cpu"), { 1, 1, 1, 1 }, { include and 1 or 4 })
    end

    local strided = tensor({ 1, 4, 2, 5, 3, 6, 7, 10, 8, 11, 9, 12 }, { 1, 2, 2, 3 }):transpose(3, 4)
    local rectangular = sm.nn.MaxPool2d({ 2, 3 })
    check.tensor(rectangular(strided):to("cpu"), { 1, 1, 1, 2 }, { 10, 12 })
    check.gradient(rectangular, { strided })
    check.gradient(sm.nn.AvgPool2d({ 2, 3 }, { stride = { 1, 2 }, padding = { 1, 1 }, count_include_pad = false }),
        { strided })
    check.tensor(maximum(pixel):to("cpu"), { 1, 0, 0, 1 }, {})
    pixel:zero_grad()
    average(pixel):sum():backward()
    check.tensor(pixel.grad:to("cpu"), { 1, 1, 1, 1 }, { 0 })
    check.tensor(sm.jit(function(x) return rectangular(x) end)(strided):to("cpu"), { 1, 1, 1, 2 }, { 10, 12 })
    check.fails("padding exceeds", function() sm.nn.MaxPool2d(2, { padding = 2 }) end)
    check.fails("invalid AvgPool2d option", function() sm.nn.AvgPool2d(2, { count_include_pad = 1 }) end)
    print("PASS " .. device .. " pooling ties, overlaps, padding, strided inputs, and numerical gradients")
end
