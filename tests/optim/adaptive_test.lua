-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.adaptive_optimizers")

local device = arg[1] or "cpu"
local placement = { device = device }
local kinds = { "RMSprop", "Adagrad" }
local function tensor(values, shape)
    return sm.tensor(values, shape, placement)
end

local function train(path, phase)
    local weight = sm.zeros({ 1, 1 }, { device = device, requires_grad = true })
    local model = sm.nn.Linear(1, 1, { weight = weight, bias = false })
    local kind = arg[4]
    local rate = kind == "Adagrad" and 0.5 or 0.2
    local optimizer = sm.optim[kind](model:parameters(), { lr = rate })
    local components = { model = model, optimizer = optimizer }
    local x, expected = tensor({ -2, -1, 1, 2 }, { 4, 1 }), tensor({ -4, -2, 2, 4 }, { 4, 1 })
    local first, last = 1, 32
    if phase == "first" then last = 11 end
    if phase == "resumed" then
        sm.checkpoint.load(path .. "/first.chk", components)
        sm.checkpoint.save(path .. "/loaded.chk", components)
        first = 12
    end
    for step = first, last do
        optimizer:zero_grad()
        local loss = sm.nn.mse_loss(model(x), expected)
        if step >= 12 then print(("%d %.9g"):format(step, loss:get())) end
        loss:backward()
        optimizer:step(step >= 12 and rate / 2 or nil)
    end
    if phase ~= "first" then assert(sm.nn.mse_loss(model(x), expected):get() < 0.05) end
    sm.checkpoint.save(path .. "/" .. phase .. ".chk", components)
end

if arg[2] then
    train(arg[3], arg[2])
    return
end

local settings = {
    RMSprop = { lr = 0.05, alpha = 0.82, eps = 0.03, weight_decay = 0.15, momentum = 0.7, centered = true },
    Adagrad = { lr = 0.05, eps = 0.03, weight_decay = 0.15, lr_decay = 0.2, initial_accumulator_value = 0.12 },
}
local gradients = { { 0.3, -0.01, 1.4 }, { 0, 0.17, -1 }, { -0.3, 0.01, 0.2 }, { 0.9, -0.07, 0.25 } }
local rates = { 0.05, 0.02, 0, 0.031 }

for _, kind in ipairs(kinds) do
    local p = tensor({ 1.25, -0.75, 0.5 })
    local idle = tensor({ 4, 5 })
    local options = settings[kind]
    local make = sm.optim[kind]
    local opt = make({ p, idle }, options)
    assert(opt:state_dict().states[1] == false)
    for step, values in ipairs(gradients) do
        local g = tensor(values)
        if step % 2 == 0 then
            p.grad = g
            opt:step(rates[step])
        else
            opt:step_with_grads({ g, false }, rates[step])
        end
        local expected = fixture[kind][step]
        local state = opt:state_dict().states[1]
        assert(state.step == step)
        for name, reference in pairs(expected) do
            check.tensor(name == "parameter" and p or state[name], { 3 }, reference, 1.5e-6)
        end
        check.tensor(g, { 3 }, values, 1e-7)
    end
    assert(idle:version() == 0 and opt:state_dict().states[2] == false)
    local checkpoint = opt:state_dict()
    local reference_p = p:clone()
    local reference_opt = make({ reference_p, idle:clone() }, options)
    reference_opt:load_state_dict(checkpoint)
    checkpoint.states[1].unexpected = true
    check.fails("unexpected optimizer state field", function() opt:load_state_dict(checkpoint) end)
    checkpoint.states[1].unexpected = nil
    opt:step_with_grads({ tensor({ 0.1, 0.2, 0.3 }), false })
    reference_opt:step_with_grads({ tensor({ 0.1, 0.2, 0.3 }), false })
    check.tensor(p, { 3 }, reference_p:to_table({ flat = true }))

    local alternate_options = { lr = 0.2, eps = 0.25, initial_accumulator_value = 0.1,
        maximize = true, weight_decay = 0.1 }
    if kind == "RMSprop" then alternate_options.alpha = 0.5 end
    local outside, inside = tensor({ 1 }), tensor({ 1 })
    local grouped = make({ { params = { outside } }, { params = { inside }, eps_in_sqrt = true, lr = 0.2 } },
        alternate_options)
    local g = tensor({ 0.05 })
    grouped:step_with_grads({ g, g }, 0.4)
    local total = kind == "Adagrad" and 0.1025 or 0.05125
    check.tensor(outside, { 1 }, { 1 - 0.4 * 0.05 / (math.sqrt(total) + 0.25) }, 1e-7)
    check.tensor(inside, { 1 }, { 1 - 0.2 * 0.05 / math.sqrt(total + 0.25) }, 1e-7)
    local state = grouped:state_dict()
    assert(state.groups[2].settings.eps_in_sqrt and not state.groups[1].settings.eps_in_sqrt)
    local version = outside:version()
    check.fails("gradient shape", function() grouped:step_with_grads({ g, tensor({ 1, 2 }) }) end)
    assert(outside:version() == version and grouped:state_dict().states[1].step == 1)
    check.fails("positive and finite", function() make({ p }, { eps = 0 }) end)
    check.fails("must be a boolean", function() make({ p }, { eps_in_sqrt = 1 }) end)
end

-- Optional RMSprop buffers are allocated and restored per group.
local a, b = tensor({ 0 }), tensor({ 0 })
local grouped = sm.optim.RMSprop({ { params = { a }, centered = true }, { params = { b }, momentum = 0.5 } })
grouped:step_with_grads({ tensor({ 1 }), tensor({ 1 }) })
local grouped_state = grouped:state_dict()
assert(grouped_state.states[1].grad_avg and not grouped_state.states[1].momentum_buffer)
assert(grouped_state.states[2].momentum_buffer and not grouped_state.states[2].grad_avg)
grouped:load_state_dict(grouped_state)
grouped_state.states[1].grad_avg = tensor({ 1, 2 })
check.fails("optimizer moment", function() grouped:load_state_dict(grouped_state) end)
assert(grouped:state_dict().states[1].grad_avg:shape()[1] == 1)
check.fails("alpha must be in", function() sm.optim.RMSprop({ { params = { a }, alpha = 1.01 } }) end)

print("PASS " .. device .. " RMSprop and Adagrad vs LibTorch, per-group state, epsilon placement, and validated restore")
