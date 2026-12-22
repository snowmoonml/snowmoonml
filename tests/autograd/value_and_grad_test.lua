-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function scalar(value) return sm.tensor({ value }, {}, { device = device }) end

local function close(left, right)
    assert((left - right):abs():max():get() < 2e-6, "functional and eager training differ")
end

local x, y = scalar(2):requires_grad_(), scalar(3):requires_grad_()
local previous = x * 5
previous:backward()
local original_grad = x.grad
local calls = 0
local differentiate = sm.value_and_grad(function(a, b)
    calls = calls + 1
    return a * b + a
end)
local value, gradients = differentiate(x, y)
assert(calls == 1 and value:get() == 8 and #gradients == 2)
assert(gradients[1]:get() == 4 and gradients[2]:get() == 2)
assert(not value:requires_grad() and not gradients[1]:requires_grad())
assert(x.grad == original_grad and x.grad:get() == 5 and y.grad == nil)
local _, aliased = differentiate(x, x)
assert(calls == 2 and aliased[1]:get() == 3 and aliased[2]:get() == 2)

local order = { 4, 1 }
local selected = sm.value_and_grad(function(a, missing, tag, b, ...)
    assert(missing == nil and tag == "tag" and select("#", ...) == 1)
    return a * b + a, { derived = b * 5, tag = tag }
end, { argnums = order, has_aux = true })
order[1] = 3
local selected_value, selected_gradients, aux = selected(x, nil, "tag", y, nil)
assert(selected_value:get() == 8 and aux.tag == "tag" and aux.derived:get() == 15)
assert(#selected_gradients == 2 and selected_gradients[1]:get() == 2 and selected_gradients[2]:get() == 4)
local unused_result, unused = sm.value_and_grad(function(a, b) return a end)(x, y)
assert(unused_result:get() == 2 and unused[1]:get() == 1 and unused[2]:get() == 0)
assert(not unused_result:requires_grad() and x:requires_grad())
local captured_value, captured_grad = sm.value_and_grad(function() return x end)(y)
assert(captured_value:get() == 2 and not captured_value:requires_grad() and captured_grad[1]:get() == 0)
local compiled = sm.value_and_grad(sm.jit(function(a) return (a * a):sum() end))
local compiled_value, compiled_grad = compiled(x)
assert(compiled_value:get() == 4 and compiled_grad[1]:get() == 4)

local generator = sm.random.generator(41)
local dropout = sm.value_and_grad(function(a) return sm.nn.dropout(a, 0.5, generator):sum() end)
local dropout_value, dropout_grad = dropout(sm.ones({ 8 }, { device = device }))
assert(generator:state_dict().block_low == 2 and dropout_value:get() == dropout_grad[1]:sum():get())

check.fails("duplicate position", function() sm.value_and_grad(function() end, { argnums = { 1, 1 } }) end)
check.fails("positive integer positions", function() sm.value_and_grad(function() end, { argnums = 0 }) end)
check.fails("exceeds the number of arguments", function()
    sm.value_and_grad(function() end, { argnums = 2 })(x)
end)
check.fails("scalar tensor result", function() sm.value_and_grad(function() return sm.zeros({ 2 }) end)(x) end)
assert(sm.grad(function(a) return (sm.value_and_grad(function(b) return b * b end)(a)) end)(x):get() == 4)
check.fails("forward failure", function() sm.value_and_grad(function() error("forward failure") end)(x) end)
assert((x * 2):requires_grad() and x.grad == original_grad)

local function objective(w1, b1, w2, b2, features, labels)
    local hidden = (features:matmul(w1) + b1):tanh()
    local logits = hidden:matmul(w2) + b2
    return sm.nn.cross_entropy(logits, labels), logits
end

local function weights()
    local result = {}
    for i, shape in ipairs({ { 4, 6 }, { 6 }, { 6, 3 }, { 3 } }) do
        result[i] = sm.rand(shape, sm.random.key(i), { device = device }):requires_grad_()
    end
    return result
end

local eager, functional = weights(), weights()
local eager_optimizer = sm.optim.AdamW(eager, { lr = 0.02 })
local functional_optimizer = sm.optim.AdamW(functional, { lr = 0.02 })
local step = sm.value_and_grad(objective, { argnums = { 1, 2, 3, 4 }, has_aux = true })
local features = sm.randn({ 8, 4 }, sm.random.key(18), { device = device })
local labels = sm.indices({ 1, 2, 1, 3, 2, 2, 1, 3 }, nil, { device = device })
for _ = 1, 4 do
    eager_optimizer:zero_grad()
    local expected, logits = objective(eager[1], eager[2], eager[3], eager[4], features, labels)
    expected:backward()
    local actual, grads, predictions = step(functional[1], functional[2], functional[3], functional[4], features, labels)
    close(actual, expected)
    close(predictions, logits)
    for i = 1, #eager do
        close(grads[i], eager[i].grad)
        assert(functional[i].grad == nil)
    end
    eager_optimizer:step()
    functional_optimizer:step_with_grads(grads)
    for i = 1, #eager do close(functional[i], eager[i]) end
end
local eager_state, functional_state = eager_optimizer:state_dict(), functional_optimizer:state_dict()
for i, expected in ipairs(eager_state.states) do
    local actual = functional_state.states[i]
    assert(expected.step == 4 and actual.step == expected.step)
    close(actual.first, expected.first)
    close(actual.second, expected.second)
end

print("PASS " .. device .. " one-pass value_and_grad, argument selection, auxiliary output, and AdamW parity")
