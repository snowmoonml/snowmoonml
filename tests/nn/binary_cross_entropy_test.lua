-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local loss = sm.nn.binary_cross_entropy_with_logits
local ln2 = math.log(2)

local function tensor(values, shape, format)
    return sm.tensor(values, shape, { device = device, dtype = format })
end

local x = tensor({ 0 }, {}):requires_grad_()
local y = tensor({ 0.25 }, {}):requires_grad_()
local scalar = loss(x, y, { weight = 2, pos_weight = 3 })
check.tensor(scalar, {}, { 3 * ln2 }, 3e-7)
scalar:backward()
check.tensor(x.grad, {}, { 0 })
check.tensor(y.grad, {}, { 4 * ln2 }, 3e-7)

local scores = tensor({ 0, 0, 0, 0 }, { 2, 2 }):requires_grad_()
local labels = tensor({ 0, 0.25, 1, 0.75 }, { 2, 2 }):requires_grad_()
local options = { weight = tensor({ 1, 4 }, { 2, 1 }), pos_weight = tensor({ 3, 2 }), reduction = "none" }
local elements = loss(scores:transpose(1, 2), labels:transpose(1, 2), options)
check.tensor(elements, { 2, 2 }, { ln2, 2 * ln2, 6 * ln2, 7 * ln2 }, 5e-7)
elements:backward(tensor({ 2, 4, -3, 5 }, { 2, 2 }):transpose(1, 2))
check.tensor(scores.grad, { 2, 2 }, { 1, 0, 3, -12.5 })
check.tensor(labels.grad, { 2, 2 }, { 4 * ln2, 32 * ln2, -3 * ln2, 20 * ln2 }, 2e-6)

local tail_scores = tensor({ -20, 20, -100, 100, -110, 110 }):requires_grad_()
local tail_targets = tensor({ 0, 1, 0, 1, 0, 1 })
local tail_weights = tensor({ 1, 1, 1, 1, 1e20, 1e20 })
local tails = loss(tail_scores, tail_targets, { weight = tail_weights, reduction = "none" })
tails:sum():backward()
-- For these logits, exp(-abs(x)) differs from log1p(exp(-abs(x))) by less than 2e-9 relatively.
for index, logit in ipairs({ -20, 20, -100, 100, -110, 110 }) do
    local expected = math.exp(-math.abs(logit)) * tail_weights:get(index)
    local tolerance = math.max(1e-45, 2e-7 * expected)
    assert(math.abs(tails:get(index) - expected) <= tolerance, "saturated forward loss at " .. logit)
    local derivative = logit > 0 and -expected or expected
    assert(math.abs(tail_scores.grad:get(index) - derivative) <= tolerance, "saturated logit gradient at " .. logit)
end

local weights, targets = tensor({ 1, 3, 0 }), tensor({ 0, 1, 1 })
local full, split = tensor({ 0, 0, 0 }):requires_grad_(), tensor({ 0, 0, 0 }):requires_grad_()
local mean = loss(full, targets, { weight = weights })
check.tensor(mean, {}, { 4 * ln2 / 3 }, 1e-7)
mean:backward()
for _, bounds in ipairs({ { 1, 1 }, { 2, 3 } }) do
    local first, last = unpack(bounds)
    local partial = loss(split:slice(1, first, last), targets:slice(1, first, last),
        { weight = weights:slice(1, first, last), reduction = "sum" })
    local scaled = partial / 3
    scaled:backward()
end
check.tensor(full.grad, { 3 }, { 1 / 6, -0.5, 0 }, 1e-7)
check.tensor(split.grad, { 3 }, full.grad:to_table())

local inputs = { tensor({ -2, 0.25, 3 }), tensor({ 0.2, 0.4, 0.8 }) }
check.gradient(function(a, b) return loss(a, b, { pos_weight = weights, reduction = "none" }) end, inputs)

local wide_shape = { 2, 2, 1, 1, 1, 1, 1, 1, 1 }
local wide_logits = tensor({ 0, 0, 0, 0 }, wide_shape):requires_grad_()
local wide_targets = tensor({ 0, 1, 0, 0 }, wide_shape):transpose(1, 2)
local wide = loss(wide_logits:transpose(1, 2), wide_targets, { reduction = "none" })
check.tensor(wide, wide_shape, { ln2, ln2, ln2, ln2 }, 1e-7)
wide:backward(tensor({ 1, 2, 3, 4 }, wide_shape):transpose(1, 2))
check.tensor(wide_logits.grad, wide_shape, { 0.5, -1, 1.5, 2 })

local bf16 = tensor({ 0, 20 }, { 2 }, "bfloat16"):requires_grad_()
local mixed = loss(bf16, tensor({ 0, 1 }, { 2 }, "bfloat16"), { reduction = "none" })
assert(mixed:dtype() == "float32")
mixed:sum():backward()
assert(bf16.grad:dtype() == "float32")
check.tensor(bf16.grad, { 2 }, { 0.5, -math.exp(-20) }, 1e-15)

local empty = tensor({}, { 0, 2 }):requires_grad_()
local empty_targets = tensor({}, { 0, 2 })
check.tensor(loss(empty, empty_targets, { reduction = "none" }), { 0, 2 }, {})
local empty_sum = loss(empty, empty_targets, { reduction = "sum" })
check.tensor(empty_sum, {}, { 0 })
empty_sum:backward()
assert(empty.grad:numel() == 0)
local empty_mean = loss(empty, empty_targets):get()
assert(empty_mean ~= empty_mean)

local traced = sm.jit(function(a, b, w)
    return loss(a, b, { weight = w, pos_weight = 2, reduction = "sum" })
end)
local matrix, same_shape = tensor({ 0, 0 }, { 2, 1 }), tensor({ 1, 0 }, { 2, 1 })
local row_weights = tensor({ 2, 3 }, { 2, 1 })
check.tensor(traced(matrix, same_shape, row_weights), {}, { 7 * ln2 }, 5e-7)
matrix:requires_grad_()
traced(matrix, same_shape, row_weights):backward()
check.tensor(matrix.grad, { 2, 1 }, { -2, 1.5 })
row_weights:requires_grad_()
check.fails("weights must not require gradients", function() traced(matrix, same_shape, row_weights) end)

check.fails("targets must match logits shape", function() loss(matrix, tensor({ 0, 1 })) end)
check.fails("cannot broadcast to the requested shape", function()
    loss(matrix, same_shape, { weight = tensor({ 1, 2 }) })
end)
check.fails("weights must not require gradients", function() loss(matrix, same_shape, { pos_weight = row_weights }) end)
check.fails("finite and non-negative", function() loss(matrix, same_shape, { weight = -1 }) end)
check.fails("finite and non-negative", function() loss(matrix, same_shape, { pos_weight = 1e100 }) end)
check.fails("unknown binary cross-entropy option", function() loss(matrix, same_shape, { axis = 2 }) end)
check.fails("targets must be a float32, float64, or bfloat16 tensor", function()
    loss(matrix, sm.indices({ 0, 1 }, { 2, 1 }, { device = device }))
end)

local captured_weight = tensor({ 1, 2 }, { 2, 1 })
local saved = loss(matrix, same_shape, { weight = captured_weight })
captured_weight:set_(2, 1, 1)
check.fails("modified in place", function() saved:backward() end)

do
    local x = tensor({ 0.4, -0.8, 1.2 }, { 3 })
    local y = tensor({ 1, 0, 0.35 }, { 3 })
    local dx = tensor({ 0.2, -0.5, 0.75 }, { 3 })
    local dy = tensor({ -0.3, 0.6, 0.1 }, { 3 })
    local w = tensor({ 1.5, 0.5, 2 }, { 3 })
    local p = tensor({ 2, 3, 1.5 }, { 3 })
    local seed = tensor({ 0.7, -1.2, 0.4 }, { 3 })
    local function objective(a, b, weight_arg, pos_arg)
        return loss(a, b, { weight = weight_arg, pos_weight = pos_arg, reduction = "none" })
    end
    local value, tangent = sm.jvp(function(a, b)
        return objective(a, b, w, p)
    end, { x, y }, { dx, dy })
    local expected_value = objective(x, y, w, p)
    check.tensor(value, { 3 }, expected_value:to_table({ flat = true }))
    local gx, gy = sm.grad(function(a, b)
        return (objective(a, b, w, p) * seed):sum()
    end)(x, y)
    local expected_tangent = (gx * dx + gy * dy):sum()
    assert(math.abs((tangent * seed):sum():get() - expected_tangent:get()) <= 3e-5)

    local dw = tensor({ 0.1, -0.2, 0.3 }, { 3 })
    local dp = tensor({ -0.4, 0.5, 0.2 }, { 3 })
    local weighted_value, weighted_tangent = sm.jvp(function(a, b, c, d)
        return objective(a, b, c, d)
    end, { x, y, w, p }, { dx, dy, dw, dp })
    local step = 1e-3
    local high = objective(x + step * dx, y + step * dy, w + step * dw, p + step * dp)
    local low = objective(x - step * dx, y - step * dy, w - step * dw, p - step * dp)
    local finite = (high - low) / (2 * step)
    assert((weighted_tangent - finite):abs():max():get() <= 3e-4,
        "binary cross-entropy JVP mismatched finite differences")
    check.tensor(weighted_value, { 3 }, expected_value:to_table({ flat = true }))

    local function scalar_objective(a)
        return (objective(a, y, w, p) * seed):sum()
    end
    local gradient_direction, hvp = sm.jvp(sm.grad(scalar_objective), { x }, { dx })
    assert(gradient_direction:shape()[1] == 3)
    local plus = sm.grad(scalar_objective)(x + step * dx)
    local minus = sm.grad(scalar_objective)(x - step * dx)
    local finite_hvp = (plus - minus) / (2 * step)
    assert((hvp - finite_hvp):abs():max():get() <= 1e-3,
        "binary cross-entropy higher-order JVP mismatch")

    local tail_x = tensor({ -20, 20, -100, 100 })
    local tail_y = tensor({ 0, 1, 0, 1 })
    local tail_dx = tensor({ 0.5, -0.25, 1, -2 })
    local _, tail_tangent = sm.jvp(function(a)
        return loss(a, tail_y, { weight = tensor({ 1, 1, 1e20, 1e20 }), reduction = "none" })
    end, { tail_x }, { tail_dx })
    local tail_plus = loss(tail_x + step * tail_dx, tail_y,
        { weight = tensor({ 1, 1, 1e20, 1e20 }), reduction = "none" })
    local tail_minus = loss(tail_x - step * tail_dx, tail_y,
        { weight = tensor({ 1, 1, 1e20, 1e20 }), reduction = "none" })
    local tail_finite = (tail_plus - tail_minus) / (2 * step)
    assert((tail_tangent - tail_finite):abs():max():get() <= 2e-5,
        "binary cross-entropy saturated JVP mismatch")
end

print("PASS " .. device .. " weighted binary cross-entropy, saturated tails, gradients, JVP, higher-order, and reduction")
