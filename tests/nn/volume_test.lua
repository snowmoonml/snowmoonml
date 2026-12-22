-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function tensor(values, shape)
    return sm.tensor(values, shape, options)
end

local conv = sm.nn.Conv3d(1, 1, { 2, 1, 1 }, { bias = false, device = device })
local temporal = tensor({ 1, 2, 3 }, { 1, 3, 1, 1, 1 }):requires_grad_()
sm.no_grad(conv.weight.copy_, conv.weight, tensor({ 2, 5 }, { 1, 2, 1, 1, 1 }))
local filtered = conv(temporal)
check.tensor(filtered, { 1, 2, 1, 1, 1 }, { 12, 19 })
filtered:sum():backward()
check.tensor(temporal.grad, { 1, 3, 1, 1, 1 }, { 2, 7, 5 })
check.tensor(conv.weight.grad, { 1, 2, 1, 1, 1 }, { 3, 5 })

local settings = { groups = 2, stride = { 2, 1, 2 }, padding = { 1, 0, 1 }, dilation = { 1, 2, 1 }, seed = 13, device = device }
local kernel = { 2, 2, 2 }
local grouped = sm.nn.Conv3d(2, 4, kernel, settings)
local values = {}
for i = 1, 54 do values[i] = ((i * 17) % 29 - 14) / 16 end
local input = tensor(values, { 1, 3, 3, 3, 2 }):transpose(2, 4):requires_grad_()
local first = sm.nn.Conv3d(1, 2, kernel, { stride = settings.stride, padding = settings.padding,
    dilation = settings.dilation, device = device })
local second = sm.nn.Conv3d(1, 2, kernel, { stride = settings.stride, padding = settings.padding,
    dilation = settings.dilation, device = device })
sm.no_grad(function()
    first.weight:copy_(grouped.weight:slice(1, 1, 2))
    first.bias:copy_(grouped.bias:slice(1, 1, 2))
    second.weight:copy_(grouped.weight:slice(1, 3, 4))
    second.bias:copy_(grouped.bias:slice(1, 3, 4))
end)
local volumes = grouped(input)
local reference = sm.concat({ first(input:slice(5, 1, 1)), second(input:slice(5, 2, 2)) }, 5)
local expected_shape, expected = reference:shape(), reference:to_table({ flat = true })
check.tensor(volumes, { 1, 2, 1, 2, 4 }, expected, 1e-6)
local compiled = sm.jit(function(x, w, b)
    return grouped.forward(setmetatable({ weight = w, bias = b }, { __index = grouped }), x)
end)
check.tensor(compiled(input, grouped.weight, grouped.bias), expected_shape, expected, 1e-6)
check.gradient(function(x, w, b)
    return grouped.forward(setmetatable({ weight = w, bias = b }, { __index = grouped }), x)
end, { input:detach(), grouped.weight:detach(), grouped.bias:detach() })
check.tensor(grouped(tensor({}, { 0, 3, 3, 3, 2 })), { 0, 2, 1, 2, 4 }, {})
local short = tensor({ 9 }, { 1, 1, 1, 1, 1 }):requires_grad_()
local no_windows = conv(short)
check.tensor(no_windows, { 1, 0, 1, 1, 1 }, {})
no_windows:sum():backward()
check.tensor(short.grad, { 1, 1, 1, 1, 1 }, { 0 })

local volume = tensor({ 1, 9, 9, 5, 9, 0, 4, 2 }, { 1, 2, 2, 2, 1 }):requires_grad_()
local maximum = sm.nn.MaxPool3d(2)
local pooled = maximum(volume)
check.tensor(pooled, { 1, 1, 1, 1, 1 }, { 9 })
pooled:sum():backward()
check.tensor(volume.grad, { 1, 2, 2, 2, 1 }, { 0, 1, 0, 0, 0, 0, 0, 0 })
check.tensor(sm.nn.AvgPool3d(2)(volume), { 1, 1, 1, 1, 1 }, { 39 / 8 })

local line = tensor({ 1, 2, 3, 4 }, { 1, 1, 1, 4, 1 }):requires_grad_()
local window, stride, padding = { 1, 1, 3 }, { 1, 1, 4 }, { 0, 0, 1 }
local average = sm.nn.AvgPool3d(window, { stride = stride, padding = padding, ceil_mode = true })
local exclude = sm.nn.AvgPool3d(window, { stride = stride, padding = padding, ceil_mode = true, count_include_pad = false })
local divisor = sm.nn.AvgPool3d(window, { stride = stride, padding = padding, ceil_mode = true, divisor_override = 7 })
check.tensor(average(line), { 1, 1, 1, 2, 1 }, { 1, 2 })
check.tensor(exclude(line), { 1, 1, 1, 2, 1 }, { 1.5, 4 })
check.tensor(divisor(line), { 1, 1, 1, 2, 1 }, { 3 / 7, 4 / 7 }, 1e-7)
average(line):sum():backward()
check.tensor(line.grad, { 1, 1, 1, 4, 1 }, { 1 / 3, 1 / 3, 0, 0.5 }, 1e-7)
check.gradient(exclude, { line:detach() })
local strided = sm.nn.MaxPool3d({ 1, 1, 2 }, { stride = { 1, 1, 2 }, padding = { 0, 0, 1 }, ceil_mode = true })
check.tensor(strided(line:slice(4, 1, 3)), { 1, 1, 1, 2, 1 }, { 1, 3 })
local skip = sm.nn.MaxPool3d({ 2, 1, 1 }, { padding = { 1, 0, 0 }, dilation = { 2, 1, 1 } })
local skipped = skip(short)
check.tensor(skipped, { 1, 1, 1, 1, 1 }, { -math.huge })
short:zero_grad()
skipped:sum():backward()
check.tensor(short.grad, { 1, 1, 1, 1, 1 }, { 0 })
local nan = maximum(tensor({ 1, 0 / 0, 2, 3, 4, 5, 6, 7 }, { 1, 2, 2, 2, 1 }))
assert(nan:isnan():all():get())
local replay = sm.jit(function(x) return average(x) end)
check.tensor(replay(line), { 1, 1, 1, 2, 1 }, { 1, 2 })
check.fails("groups must divide", function() sm.nn.Conv3d(2, 3, 2, { groups = 2 }) end)
check.fails("expects a triple", function() sm.nn.Conv3d(2, 2, { 2, 2, 2, 2 }) end)
check.fails("ceil_mode must be a boolean", function() sm.nn.AvgPool3d(2, { ceil_mode = 1 }) end)
check.fails("padding exceeds half", function() sm.nn.MaxPool3d(2, { padding = { 0, 2, 0 } }) end)

print("PASS " .. device .. " volumetric convolution, grouped and strided gradients, max/average pooling, and JIT")
