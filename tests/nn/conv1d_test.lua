-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    check.fails("groups must be a positive integer", function() sm.nn.Conv1d(2, 2, 3, { groups = 0 }) end)
    check.fails("groups must divide", function() sm.nn.Conv1d(3, 4, 3, { groups = 2 }) end)
    check.fails("groups must divide", function() sm.nn.Conv1d(4, 3, 3, { groups = 2 }) end)
    check.fails("bias must be a boolean", function() sm.nn.Conv1d(2, 2, 3, { bias = 1 }) end)
    check.fails("expected Conv1d options table", function() sm.nn.Conv1d(1, 2, 3, false) end)
    check.fails("Conv1d stride", function() sm.nn.Conv1d(1, 2, 3, { stride = false }) end)
    check.fails("Conv1d padding", function() sm.nn.Conv1d(1, 2, 3, { padding = false }) end)
    check.fails("Conv1d dilation", function() sm.nn.Conv1d(1, 2, 3, { dilation = 0 }) end)
    local options = { stride = 2, padding = 1, seed = 48, device = device }
    local conv = sm.nn.Conv1d(1, 2, 3, options)
    sm.no_grad(function()
        for channel = 1, 2 do
            conv.bias:set_(channel, channel)
            for tap = 1, 3 do
                conv.weight:set_((channel == 1 and 1 or -1) * tap, channel, tap, 1)
            end
        end
    end)
    local input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 4, 1 }, { device = device })
    check.tensor(conv(input), { 2, 2, 2 }, { 9, -6, 21, -18, 29, -26, 45, -42 })
    conv(input):sum():backward()
    check.tensor(conv.weight.grad, { 2, 3, 1 }, { 8, 16, 20, 8, 16, 20 })
    check.tensor(conv.bias.grad, { 2 }, { 4, 4 })
    check.gradient(conv, { input })

    local dilated = sm.nn.Conv1d(1, 1, 2, { dilation = 2, padding = 1, stride = 2, device = device })
    sm.no_grad(dilated.weight.copy_, dilated.weight, sm.tensor({ 2, 3 }, { 1, 2, 1 }, { device = device }))
    local signal = sm.tensor({ 1, 2, 3, 4, 5 }, { 1, 5, 1 }, { device = device }):requires_grad_()
    local output = dilated(signal)
    check.tensor(output:to("cpu"), { 1, 3, 1 }, { 6, 16, 8 })
    output:sum():backward()
    check.tensor(signal.grad:to("cpu"), { 1, 5, 1 }, { 0, 5, 0, 5, 0 })
    check.tensor(dilated.weight.grad:to("cpu"), { 1, 2, 1 }, { 6, 6 })

    do
        local function values(shape, offset)
            local data, count = {}, 1
            for _ = 1, shape[1] * shape[2] * shape[3] do
                data[count] = ((count * 7 + offset) % 13 - 6) / 17
                count = count + 1
            end
            return sm.tensor(data, shape, { device = device })
        end
        for _, config in ipairs({
            { stride = 2, padding = 1, dilation = 2, groups = 1 },
            { stride = 1, padding = 2, dilation = 1, groups = 2 },
        }) do
            local grouped = config.groups == 2
            local in_channels, out_channels = grouped and 2 or 1, grouped and 2 or 1
            local layer = sm.nn.Conv1d(in_channels, out_channels, 3,
                { stride = config.stride, padding = config.padding, dilation = config.dilation,
                    groups = config.groups, bias = true, seed = 91, device = device })
            local point = values({ 1, 5, in_channels }, 1)
            local direction = values({ 1, 5, in_channels }, 5)
            local function objective(x)
                local y = layer(x)
                return (y * y * y):sum()
            end
            local first = sm.grad(objective)
            local reverse = sm.grad(function(x)
                return (first(x) * direction):sum()
            end)(point)
            local _, forward_over_reverse = sm.jvp(first, { point }, { direction })
            assert((reverse - forward_over_reverse):abs():max():get() <= 2e-5,
                "Conv1d jvp(grad) differs from grad(grad)")
            local step = 1e-2
            local numeric = (first(point + step * direction) - first(point - step * direction)) / (2 * step)
            assert((reverse - numeric):abs():max():get() <= 2e-2,
                "Conv1d higher-order derivative differs from finite difference")
        end
    end

    local frames = sm.arange(48, { device = device, dtype = "float32" })
        :reshape({ 2, 4, 6 }):transpose(2, 3):requires_grad_()
    for _, groups in ipairs({ 2, 4 }) do
        local use_bias = groups == 2
        local grouped = sm.nn.Conv1d(4, 8, 3,
            { groups = groups, stride = 2, padding = 2, dilation = 2, bias = use_bias, device = device, seed = 71 })
        assert(grouped.groups == groups and (grouped.bias ~= nil) == use_bias)
        local input_width, output_width = 4 / groups, 8 / groups
        local reference, layers = {}, {}
        local separate = frames:clone():detach():requires_grad_()
        for group = 1, groups do
            local layer = sm.nn.Conv1d(input_width, output_width, 3,
                { stride = 2, padding = 2, dilation = 2, bias = use_bias, device = device, seed = 71 })
            local first, last = (group - 1) * output_width + 1, group * output_width
            sm.no_grad(layer.weight.copy_, layer.weight, grouped.weight:slice(1, first, last))
            if use_bias then
                sm.no_grad(grouped.bias:slice(1, first, last).add_, grouped.bias:slice(1, first, last), group)
                sm.no_grad(layer.bias.copy_, layer.bias, grouped.bias:slice(1, first, last))
            end
            layers[group] = layer
            reference[group] = layer(separate:slice(3, (group - 1) * input_width + 1, group * input_width))
        end
        local expected, actual = sm.concat(reference, 3), grouped(frames)
        check.tensor(actual:to("cpu"), { 2, 3, 8 }, expected:to_table({ flat = true }), 2e-6)
        frames:zero_grad()
        actual:sum():backward()
        expected:sum():backward()
        check.tensor(frames.grad:to("cpu"), frames:shape(), separate.grad:to_table({ flat = true }), 2e-6)
        for group, layer in ipairs(layers) do
            local first, last = (group - 1) * output_width + 1, group * output_width
            check.tensor(grouped.weight.grad:slice(1, first, last):to("cpu"), layer.weight.grad:shape(),
                layer.weight.grad:to_table({ flat = true }), 2e-6)
            if use_bias then
                check.tensor(grouped.bias.grad:slice(1, first, last):to("cpu"), layer.bias.grad:shape(),
                    layer.bias.grad:to_table({ flat = true }))
            end
        end
        local short = sm.zeros({ 0, 6, 4 }, { device = device }):requires_grad_()
        local empty = grouped(short)
        check.tensor(empty:to("cpu"), { 0, 3, 8 }, {})
        empty:sum():backward()
        check.tensor(short.grad:to("cpu"), { 0, 6, 4 }, {})
    end
end
