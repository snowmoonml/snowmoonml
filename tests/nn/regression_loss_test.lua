-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local cases = {
    { sm.nn.mse_loss, { 1, 9, 1, 0, 9, 25 }, { -2, -6, 2, 0, 6, 10 } },
    { sm.nn.l1_loss, { 1, 3, 1, 0, 3, 5 }, { -1, -1, 1, 0, 1, 1 } },
    { sm.nn.huber_loss, { 0.5, 4, 0.5, 0, 4, 8 }, { -1, -2, 1, 0, 2, 2 }, 2 },
}
for _, case in ipairs(cases) do
    local loss, expected, gradient, delta = unpack(case)
    local input = tensor({ 0, 2, 4, -2, 1, 6 }, { 2, 3 }):transpose(1, 2):requires_grad_()
    local target = sm.ones({ 3, 2 }, { device = device, requires_grad = true })
    local total, opposite = 0, {}
    for index, value in ipairs(expected) do
        total = total + value
        opposite[index] = -gradient[index]
    end
    check.tensor(loss(input, target, { reduction = "none", delta = delta }), { 3, 2 }, expected)
    check.tensor(loss(input, target, { delta = delta }), {}, { total / 6 }, 1e-6)
    local compiled = sm.jit(function(a, b)
        return loss(a, b, { reduction = "parts", delta = delta })
    end)
    local sum, count = compiled(input, target)
    check.tensor(sum, {}, { total })
    check.tensor(count, {}, { 6 })
    assert(count:device() == device and count:dtype() == "float32")
    sum:backward()
    check.tensor(input.grad, { 3, 2 }, gradient)
    check.tensor(target.grad, { 3, 2 }, opposite)
    check.gradient(function(a, b) return loss(a, b, { delta = delta, reduction = "none" }) end,
        { tensor({ -2.5, -0.5, 1.5 }), tensor({ 0, 0.25, 0.5 }) })
end

local at_delta = tensor({ -1, 0, 1 }):requires_grad_()
sm.nn.huber_loss(at_delta, tensor({ 0, 0, 0 }), { reduction = "sum" }):backward()
check.tensor(at_delta.grad, { 3 }, { -1, 0, 1 })
local small_error = tensor({ 0.25 }):requires_grad_()
sm.nn.huber_loss(small_error, tensor({ 0 }), { delta = 1e30 }):backward()
check.tensor(small_error.grad, { 1 }, { 0.25 })
check.tensor(sm.nn.huber_loss(tensor({ 1e30 }), tensor({ 0 })), {}, { 1e30 }, 1e23)
check.tensor(sm.nn.huber_loss(tensor({ math.huge }), tensor({ 0 })), {}, { math.huge })
assert(sm.nn.mse_loss(tensor({ 2 }, {}, "bfloat16"), tensor({ 0.5 }, {})):dtype() == "float32")
check.tensor(sm.nn.mse_loss(tensor({ 2 }, {}, "bfloat16"), tensor({ 0.5 }, {})), {}, { 2.25 })
local empty = sm.zeros({ 0, 2 }, { device = device })
local sum, count = sm.nn.l1_loss(empty, empty, { reduction = "parts" })
check.tensor(sum, {}, { 0 })
check.tensor(count, {}, { 0 })
check.fails("matching shapes", function() sm.nn.mse_loss(tensor({ 1, 2 }), tensor({ 0 })) end)
check.fails("float32, float64, or bfloat16", function() sm.nn.l1_loss(tensor({ 1 }, nil, "int32"), tensor({ 0 })) end)
check.fails("positive finite FP32", function() sm.nn.huber_loss(at_delta, at_delta, { delta = 1e-100 }) end)
check.fails("positive finite FP32", function() sm.nn.huber_loss(at_delta, at_delta, { delta = math.huge }) end)
check.fails("unknown regression loss option", function() sm.nn.l1_loss(at_delta, at_delta, { delta = 1 }) end)

print("PASS " .. device .. " MSE, L1, and Huber reductions, gradients, views, BF16, and JIT")
