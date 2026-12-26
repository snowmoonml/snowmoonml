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
    do
        local function values(shape, offset)
            local data, count = {}, 1
            for _ = 1, shape[1] * shape[2] * shape[3] * shape[4] do
                data[count] = ((count * 7 + offset) % 13 - 6) / 17
                count = count + 1
            end
            return tensor(data, shape)
        end
        local point = values({ 1, 3, 4, 1 }, 1)
        local direction = values({ 1, 3, 4, 1 }, 5)
        local layers = {
            sm.nn.AvgPool2d(2, { stride = 1 }),
            sm.nn.AvgPool2d({ 2, 3 }, { stride = { 1, 2 }, padding = { 1, 1 } }),
            sm.nn.AvgPool2d({ 2, 3 }, { stride = { 1, 2 }, padding = { 1, 1 }, count_include_pad = false }),
            sm.nn.AvgPool2d(3, { stride = 2, padding = 1, ceil_mode = true }),
            sm.nn.AvgPool2d(3, { stride = 2, padding = 1, ceil_mode = true, count_include_pad = false }),
        }
        for _, layer in ipairs(layers) do
            local function objective(x)
                local y = layer(x)
                return (y * y * y):sum()
            end
            local first = sm.grad(objective)
            local reverse = sm.grad(function(x)
                return (first(x) * direction):sum()
            end)(point)
            local _, mixed = sm.jvp(first, { point }, { direction })
            assert((reverse - mixed):abs():max():get() <= 2e-5,
                "AvgPool2d jvp(grad) differs from grad(grad)")
            local step = 1e-2
            local numeric = (first(point + step * direction) - first(point - step * direction)) / (2 * step)
            assert((reverse - numeric):abs():max():get() <= 2e-2,
                "AvgPool2d higher-order derivative differs from finite difference")
        end
        for _, layer in ipairs({
            sm.nn.MaxPool2d(2, { stride = 1 }),
            sm.nn.MaxPool2d({ 2, 3 }, { stride = { 1, 2 }, padding = { 1, 1 } }),
            sm.nn.MaxPool2d(3, { stride = 2, padding = 1, ceil_mode = true }),
        }) do
            local unique = values({ 1, 3, 4, 1 }, 17)
            local unique_direction = values({ 1, 3, 4, 1 }, 23)
            local function function_value(x)
                local y = layer(x)
                return (y * y * y):sum()
            end
            local first = sm.grad(function_value)
            local reverse = sm.grad(function(x)
                return (first(x) * unique_direction):sum()
            end)(unique)
            local _, mixed = sm.jvp(first, { unique }, { unique_direction })
            assert((reverse - mixed):abs():max():get() <= (device == "cuda" and 1e-4 or 2e-5),
                "MaxPool2d jvp(grad) differs from grad(grad)")
            local _, forward_tangent = sm.jvp(function(x) return layer(x) end, { unique }, { unique_direction })
            assert(forward_tangent:shape()[1] == layer(unique):shape()[1]
                and forward_tangent:isfinite():all():get(), "MaxPool2d jvp produced an invalid tangent")
            local step = 1e-2
            local numeric = (first(unique + step * unique_direction)
                - first(unique - step * unique_direction)) / (2 * step)
            assert((reverse - numeric):abs():max():get() <= (device == "cuda" and 3e-2 or 2e-2),
                "MaxPool2d higher-order derivative differs from finite difference")
        end
    end
    do
        local raw = tensor({ 5, 5, 1, 5, 2, 4 }, { 1, 2, 3, 1 }):cast("bfloat16")
        for _, layer in ipairs({ sm.nn.MaxPool2d(2, { stride = 1 }),
            sm.nn.AvgPool2d(2, { stride = 1, padding = 1, count_include_pad = false }) }) do
            local input_bf = raw:requires_grad_()
            local output = layer(input_bf)
            assert(output:dtype() == "bfloat16")
            local ref_input = raw:detach():cast("float32"):requires_grad_()
            local reference = layer(ref_input):cast("bfloat16")
            assert((output:cast("float32") - reference:cast("float32")):abs():max():get() == 0)
            local probe = sm.ones(output:shape(), { device = device })
            local loss = (output:cast("float32") * probe):sum()
            loss:backward()
            assert(input_bf.grad and input_bf.grad:dtype() == "float32" and input_bf.grad:isfinite():all():get())
        end
        local volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 2, 2 }, { device = device }):cast("bfloat16")
        local pooled = sm.nn.MaxPool3d({ 1, 2, 2 })(volume)
        assert(pooled:dtype() == "bfloat16")
        local adaptive = sm.nn.AdaptiveAvgPool2d({ 1, 1 })(raw)
        assert(adaptive:dtype() == "bfloat16")
        assert(sm.nn.AdaptiveAvgPool3d(1)(volume):dtype() == "bfloat16")
    end
    print("PASS " .. device .. " pooling ties, overlaps, padding, strided inputs, higher-order, and numerical gradients")
end
