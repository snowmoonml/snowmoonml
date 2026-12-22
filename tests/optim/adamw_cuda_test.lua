-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local reference = require("tests.reference")
local compiler = require("snowmoon.backend.cuda.compiler")
local core_tensor = require("snowmoon.core.tensor")

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = "cuda" })
end

local settings = { lr = 0.012, beta1 = 0.7, beta2 = 0.83, eps = 1e-6, weight_decay = 0.21 }
local launches, enqueue = 0, compiler.enqueue
compiler.enqueue = function(name, ...)
    if name == "sm_adamw_kernel" then launches = launches + 1 end
    return enqueue(name, ...)
end

local function optimizers(parameters, expected)
    local actual, eager = sm.optim.AdamW(parameters, settings), sm.optim.AdamW(expected, settings)
    eager._try_fused = nil
    return actual, eager
end

local function equal(actual, expected)
    check.tensor(actual:to("cpu"), expected:shape(), reference.values(expected:to("cpu")), 2e-7)
end

local function compare_state(actual, eager)
    local left, right = actual:state_dict().states, eager:state_dict().states
    local left_parameters, right_parameters = actual:parameters(), eager:parameters()
    for i, parameter in ipairs(left_parameters) do
        equal(parameter, right_parameters[i])
        assert(parameter:version() == right_parameters[i]:version(), "optimizer version mismatch")
        if right[i] then
            assert(left[i] and left[i].step == right[i].step, "optimizer step mismatch")
            equal(left[i].first, right[i].first)
            equal(left[i].second, right[i].second)
        else
            assert(left[i] == false, "initialized state for a skipped parameter")
        end
    end
end

local function compare(actual, eager, kernel_count)
    local before = launches
    actual:step()
    assert(launches - before == kernel_count, "unexpected number of enqueued AdamW updates")
    eager:step()
    compare_state(actual, eager)
end

local function dense()
    local base = tensor({ -7, 0.25, -0.125, 2, 13 }, { 5 })
    return base, { base:slice(1, 2, 4):requires_grad_(), tensor({ 0.5 }, {}):requires_grad_() }
end

local base, parameters = dense()
local reference_base, expected = dense()
local actual, eager = optimizers(parameters, expected)
for step = 1, 12 do
    local values = { 999, step / 7, -0.3, step % 3 * 0.2 }
    parameters[1].grad = tensor(values):slice(1, 2, 4)
    expected[1].grad = tensor(values):slice(1, 2, 4)
    if step % 2 == 0 then
        parameters[2].grad, expected[2].grad = tensor({ 0 }, {}), tensor({ 0 }, {})
    end
    compare(actual, eager, step % 2 == 0 and 2 or 1)
    actual:zero_grad()
    eager:zero_grad()
    if step == 6 then
        local snapshot = actual:state_dict()
        actual = sm.optim.AdamW(parameters, settings)
        actual:load_state_dict(snapshot)
    end
end
compare(actual, eager, 0)
equal(base, reference_base)
assert(base:get(1) == -7 and base:get(5) == 13, "optimizer wrote outside the view")
assert(base:version() == 12 and parameters[2]:version() == 6)

local function gradient_alias()
    local first, second = tensor({ 0.5, 1 }), tensor({ 2, 3 })
    first.grad, second.grad = tensor({ 2, -1 }), first
    return { first, second }
end

local function shared_parameter()
    local base = tensor({ 0.5, -2, 3 })
    local first, second = base:slice(1, 1, 2), base:slice(1, 2, 3)
    first.grad, second.grad = tensor({ 2, -1 }), tensor({ 1, 0 })
    return { first, second }
end

local function strided()
    local weight = tensor({ 0.5, -1, 0.25, 2 }, { 2, 2 }):transpose(1, 2)
    weight.grad = tensor({ 1, 2, 3, 4 }, { 2, 2 }):transpose(1, 2)
    return { weight }
end

for _, make in ipairs({ gradient_alias, shared_parameter, strided }) do
    local fallback, baseline = optimizers(make(), make())
    compare(fallback, baseline, 0)
end

local function reuse_queued_gradients()
    local values = {}
    for i = 1, 257 do values[i] = (i % 9 - 4) / 8 end
    local weight, expected_weight, writer = tensor(values), tensor(values), tensor(values)
    local queued, baseline = optimizers({ weight }, { expected_weight })
    for step = 1, 6 do
        local gradient = {}
        for i, value in ipairs(values) do gradient[i] = value * (step / 8) end
        expected_weight.grad = tensor(gradient)
        baseline:step()
        baseline:zero_grad()
    end

    sm.memory.scope(function() end)
    sm.memory.empty_cache()
    local previous_address
    local before = launches
    for step = 1, 6 do
        weight.grad = writer * (step / 8)
        local address = tostring(core_tensor.state(weight.grad).buffer.data)
        assert(not previous_address or address == previous_address, "queued gradient storage was not reused")
        previous_address = address
        queued:step()
        queued:zero_grad()
        sm.memory.scope(function() end)
    end
    assert(launches - before == 6, "expected six queued AdamW updates")
    compare_state(queued, baseline)
end

reuse_queued_gradients()
compiler.enqueue = enqueue
print("PASS CUDA fused AdamW weights, moments, checkpoint restore, views, and staged fallback")
print("PASS CUDA queued AdamW steps with gradient allocation reuse")
