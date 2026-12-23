-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.torch_optimizers")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape or { #values }, { device = device, dtype = dtype or "float32" })
end

local initial = { 1.25, -0.75, 0.5 }
for label, case in pairs(fixture) do
    local make = sm.optim[case.kind]
    local p = tensor(initial):requires_grad_()
    local idle = tensor({ 4, 5 })
    local optimizer = make({ p, idle }, case.settings)
    assert(optimizer:state_dict().states[1] == false)
    for step, gradient in ipairs(case.gradients) do
        local g = tensor(gradient)
        local rate = case.rates[step]
        if step % 2 == 0 then
            p.grad = g
            optimizer:step(rate)
        else
            optimizer:step_with_grads({ g, false }, rate)
        end
        local expected = case.steps[step]
        check.tensor(p, { 3 }, expected.parameter, 1.5e-5)
        check.tensor(g, { 3 }, gradient, 1e-7)
        local state = optimizer:state_dict().states[1]
        assert(state.step == step and optimizer:state_dict().states[2] == false)
        for name, reference in pairs(expected) do
            if name == "parameter" then
                -- checked against p above
            elseif type(reference) == "number" then
                assert(math.abs(state[name] - reference) < 1e-6, label .. " scalar state " .. name .. " differs")
            else
                check.tensor(state[name], { 3 }, reference, 1.5e-5)
            end
        end
        assert(idle:version() == 0)
    end

    local saved = optimizer:state_dict()
    local restored_p = p:clone():detach()
    local restored = make({ restored_p, idle:clone() }, case.settings)
    restored:load_state_dict(saved)
    local g = tensor({ 0.1, 0.2, 0.3 })
    optimizer:step_with_grads({ g, false }, 0.011)
    restored:step_with_grads({ g, false }, 0.011)
    check.tensor(p, { 3 }, restored_p:to_table({ flat = true }), 1e-6)

    if case.kind == "NAdam" then
        local copy = optimizer:state_dict()
        if copy.states[1].mu_product then
            copy.states[1].mu_product = 0 / 0
            check.fails("scalar state must be finite", function() optimizer:load_state_dict(copy) end)
        end
        local path = os.tmpname()
        sm.checkpoint.save(path, { optimizer = optimizer, parameter = p }, { overwrite = true })
        local target_p = p:clone():detach()
        local target = make({ target_p, idle:clone() }, case.settings)
        sm.checkpoint.load(path, { optimizer = target, parameter = target_p })
        os.remove(path)
        check.tensor(target_p, { 3 }, p:to_table({ flat = true }), 1e-6)
        target:step_with_grads({ g, false }, 0.011)
        optimizer:step_with_grads({ g, false }, 0.011)
        check.tensor(target_p, { 3 }, p:to_table({ flat = true }), 1e-6)
    end
end

-- Parameter groups, float64 state, and validation.
local a, b = tensor({ 1, 2 }, { 2 }, "float64"), tensor({ 3 }, { 1 }, "float64")
local nadam = sm.optim.NAdam({
    { params = { a }, lr = 0.1 },
    { params = { b } },
}, { lr = 0.01, momentum_decay = 0.05, decoupled_weight_decay = true })
a.grad, b.grad = tensor({ 1, -1 }, { 2 }, "float64"), tensor({ 0.5 }, { 1 }, "float64")
nadam:step()
assert(a:dtype() == "float64" and nadam:state_dict().states[1].first:dtype() == "float64")
assert(not nadam:state_dict().groups[1].uses_default_lr and nadam:state_dict().groups[2].uses_default_lr)

check.fails("Adamax betas must be below 1", function()
    sm.optim.Adamax({ tensor({ 1 }) }, { beta1 = 1 })
end)
check.fails("Adamax eps must be positive", function()
    sm.optim.Adamax({ tensor({ 1 }) }, { eps = 0 })
end)
check.fails("NAdam betas must be below 1", function()
    sm.optim.NAdam({ tensor({ 1 }) }, { beta2 = 1 })
end)
check.fails("NAdam eps must be positive", function()
    sm.optim.NAdam({ tensor({ 1 }) }, { eps = 0 })
end)
check.fails("Adadelta rho must be in [0, 1]", function()
    sm.optim.Adadelta({ tensor({ 1 }) }, { rho = 1.1 })
end)
check.fails("Adadelta eps must be positive", function()
    sm.optim.Adadelta({ tensor({ 1 }) }, { eps = 0 })
end)
check.fails("decoupled_weight_decay must be a boolean", function()
    sm.optim.NAdam({ tensor({ 1 }) }, { decoupled_weight_decay = 1 })
end)
check.fails("maximize must be a boolean", function()
    sm.optim.Adamax({ tensor({ 1 }) }, { maximize = 1 })
end)
check.fails("unknown optimizer option", function()
    sm.optim.Adadelta({ tensor({ 1 }) }, { momentum = 0.9 })
end)

print("PASS " .. device .. " Adamax, NAdam, and Adadelta vs PyTorch, scalar state, groups, checkpoint, and validation")
