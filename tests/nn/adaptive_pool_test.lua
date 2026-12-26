-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local line = tensor({ 1, 2, 3, 4, 5 }, { 1, 1, 5, 1 }):requires_grad_()
local average = sm.nn.AdaptiveAvgPool2d({ 1, 3 })
local result = average(line)
check.tensor(result, { 1, 1, 3, 1 }, { 1.5, 3, 4.5 })
result:sum():backward()
check.tensor(line.grad, { 1, 1, 5, 1 }, { 0.5, 5/6, 1/3, 5/6, 0.5 }, 1e-7)

local peaks = tensor({ 1, 5, 2, 1, 0 }, { 1, 1, 5, 1 }):requires_grad_()
local max = sm.nn.AdaptiveMaxPool2d({ 1, 3 })
local scores = max(peaks)
check.tensor(scores, { 1, 1, 3, 1 }, { 5, 5, 1 })
scores:sum():backward()
check.tensor(peaks.grad, { 1, 1, 5, 1 }, { 0, 2, 0, 1, 0 })

local small = tensor({ 1, 3 }, { 1, 1, 2, 1 }):requires_grad_()
local expanded = sm.nn.AdaptiveAvgPool2d({ [2] = 5 })(small)
check.tensor(expanded, { 1, 1, 5, 1 }, { 1, 1, 2, 3, 3 })
expanded:sum():backward()
check.tensor(small.grad, { 1, 1, 2, 1 }, { 2.5, 2.5 })

local data = {}
for i = 1, 48 do data[i] = i - 24.5 end
local volume = tensor(data, { 1, 2, 3, 4, 2 }):transpose(2, 4):requires_grad_()
local global = sm.nn.AdaptiveAvgPool3d(1)
local pooled = global(volume)
check.tensor(pooled, { 1, 1, 1, 1, 2 }, { -0.5, 0.5 })
pooled:sum():backward()
check.tensor(volume.grad, { 1, 4, 3, 2, 2 }, sm.full({ 48 }, 1/24):to_table({ flat = true }), 1e-7)
local adaptive = sm.nn.AdaptiveMaxPool3d({ [2] = 2, [3] = 3 })
check.gradient(adaptive, { volume:detach() })
local compiled = sm.jit(function(x) return adaptive(x) end)
local expected = adaptive(volume)
check.tensor(compiled(volume), { 1, 4, 2, 3, 2 }, expected:to_table({ flat = true }))
check.tensor(compiled(volume - 1), { 1, 4, 2, 3, 2 }, (expected - 1):to_table({ flat = true }))
check.tensor(average(tensor({}, { 0, 2, 5, 1 })), { 0, 1, 3, 1 }, {})
check.fails("positive spatial extents", function() average(tensor({}, { 1, 0, 3, 1 })) end)
check.fails("positive integer", function() sm.nn.AdaptiveAvgPool3d({ 2, 0, 1 }) end)
check.fails("output axis", function() sm.nn.AdaptiveMaxPool2d({ [3] = 1 }) end)

do
    local function values(shape, offset)
        local data, count = {}, 1
        for _ = 1, shape[1] * shape[2] * shape[3] * shape[4] * (shape[5] or 1) do
            data[count] = ((count * 7 + offset) % 13 - 6) / 17
            count = count + 1
        end
        return tensor(data, shape)
    end
    for _, case in ipairs({
        { layer = sm.nn.AdaptiveAvgPool2d({ 1, 3 }), shape = { 1, 1, 5, 1 } },
        { layer = sm.nn.AdaptiveAvgPool3d({ 2, 2, 2 }), shape = { 1, 3, 4, 3, 1 } },
    }) do
        local point, direction = values(case.shape, 1), values(case.shape, 5)
        local layer = case.layer
        local function objective(x)
            local y = layer(x)
            return (y * y * y):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(x)
            return (first(x) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= (device == "cuda" and 1e-4 or 2e-5),
            "AdaptiveAvgPool jvp(grad) differs from grad(grad)")
        local step = 1e-2
        local numeric = (first(point + step * direction) - first(point - step * direction)) / (2 * step)
        assert((reverse - numeric):abs():max():get() <= (device == "cuda" and 3e-2 or 2e-2),
            "AdaptiveAvgPool higher-order derivative differs from finite difference")
    end
    do
        local point = values({ 1, 1, 5, 1 }, 1)
        local direction = values({ 1, 1, 5, 1 }, 5)
        local layer = sm.nn.AdaptiveMaxPool2d({ 1, 3 })
        local function objective(x)
            local y = layer(x)
            return (y * y * y):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(x)
            return (first(x) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= (device == "cuda" and 1e-4 or 2e-5),
            "AdaptiveMaxPool jvp(grad) differs from grad(grad)")
        local _, forward_tangent = sm.jvp(function(x) return layer(x) end, { point }, { direction })
        assert(forward_tangent:isfinite():all():get() and forward_tangent:shape()[3] == 3,
            "AdaptiveMaxPool jvp produced an invalid tangent")
        local step = 1e-2
        local numeric = (first(point + step * direction) - first(point - step * direction)) / (2 * step)
        assert((reverse - numeric):abs():max():get() <= (device == "cuda" and 3e-2 or 2e-2),
            "AdaptiveMaxPool higher-order derivative differs from finite difference")
    end
end

print("PASS " .. device .. " adaptive pooling, uneven bins, fixed and preserved axes, gradients, higher-order, and JIT")
