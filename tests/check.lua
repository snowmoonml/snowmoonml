-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local core_tensor = require("snowmoon.core.tensor")

local check = {}

function check.allocations(fn, ...)
    local allocate, count = core_tensor.empty, 0
    core_tensor.empty = function(...)
        count = count + 1
        return allocate(...)
    end
    local ok, result = pcall(fn, ...)
    core_tensor.empty = allocate
    assert(ok, result)
    return result, count
end

local function coordinates(index, shape)
    local axes, flat = {}, index - 1
    for axis = #shape, 1, -1 do
        axes[axis] = flat % shape[axis] + 1
        flat = math.floor(flat / shape[axis])
    end
    return axes
end

function check.tensor(actual, shape, values, tolerance)
    local actual_shape = actual:shape()
    assert(#actual_shape == #shape, "wrong tensor rank")
    assert(actual:numel() == #values, "wrong tensor element count")
    for axis = 1, #shape do
        assert(actual_shape[axis] == shape[axis], "wrong extent at dimension " .. axis)
    end
    for index, expected in ipairs(values) do
        local value = actual:get(unpack(coordinates(index, shape)))
        if value ~= expected then
            assert(tolerance and math.abs(value - expected) <= tolerance,
                ("element %d: expected %s, got %s"):format(index, tostring(expected), tostring(value)))
        end
    end
end

function check.gradient(fn, inputs)
    local output = fn(unpack(inputs))
    local weights = {}
    for index = 1, output:numel() do
        weights[index] = 0.25 + ((index - 1) % 7) * 0.125
    end
    weights = sm.tensor(weights, output:shape(), { device = output:device() })
    local function loss(...)
        return (fn(...) * weights):sum()
    end
    local analytic = { sm.grad(loss)(unpack(inputs)) }

    local arguments = { unpack(inputs) }
    for slot, input in ipairs(inputs) do
        local perturb = input * 1
        arguments[slot] = perturb
        local shape = input:shape()
        for index = 1, input:numel() do
            local axes = coordinates(index, shape)
            local original = input:get(unpack(axes))
            local step = 0.002 * math.max(1, math.abs(original))
            perturb:set_(original + step, unpack(axes))
            local high = perturb:get(unpack(axes))
            local upper = loss(unpack(arguments)):get()
            perturb:set_(original - step, unpack(axes))
            local low = perturb:get(unpack(axes))
            local lower = loss(unpack(arguments)):get()
            perturb:set_(original, unpack(axes))

            local numeric = (upper - lower) / (high - low)
            local actual = analytic[slot]:get(unpack(axes))
            assert(math.abs(numeric - actual) <= 0.003 * math.max(1, math.abs(numeric), math.abs(actual)),
                ("gradient input %d element %d: expected %.8g, got %.8g"):format(slot, index, numeric, actual))
        end
        arguments[slot] = input
    end
end

function check.fails(expected, fn)
    local ok, message = pcall(fn)
    assert(not ok and message:find(expected, 1, true), tostring(message))
end

function check.elementwise(name, values, extra, expected, tolerance)
    local input = sm.tensor(values)
    check.tensor(sm[name](input, unpack(extra)), { #values }, expected, tolerance)
    check.tensor(input, { #values }, values)
    assert(input:version() == 0)

    local updated = sm[name .. "_"](input, unpack(extra))
    assert(updated == input and input:version() == 1)
    check.tensor(input, { #values }, expected, tolerance)
end

return check
