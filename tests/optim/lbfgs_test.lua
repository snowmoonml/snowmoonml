-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.lbfgs")

local device = arg[1] or "cpu"
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float64" })
end

local function close(actual, expected, label, tolerance)
    local difference = math.abs(actual - expected)
    assert(difference <= (tolerance or 1e-7),
        ("%s expected %.12g, got %.12g"):format(label, expected, actual))
end

local function closure_for(optimizer, parameter, case)
    local target = case.target and tensor(case.target) or nil
    local function closure()
        optimizer:zero_grad()
        local loss
        if case.objective == "rosenbrock" then
            local first = parameter:slice(1, 1, 2)
            local shifted = parameter:slice(1, 2, 3)
            local difference = shifted - first * first
            loss = (100 * difference * difference + (1 - first) * (1 - first)):sum()
                + 0.1 * parameter:slice(1, 3, 3) * parameter:slice(1, 3, 3):sum()
        else
            loss = ((parameter - target) * (parameter - target)):sum()
            if case.maximize then loss = -loss end
        end
        loss:backward()
        return loss
    end
    return closure
end

for name, case in pairs(fixture) do
    local p = tensor(case.initial):requires_grad_()
    local options = {}
    for key, value in pairs(case.settings) do options[key] = value end
    options.maximize = case.maximize
    local optimizer = sm.optim.LBFGS({ p }, options)
    local closure = closure_for(optimizer, p, case)
    for step_index, expected in ipairs(case.steps) do
        local returned = optimizer:step(closure)
        assert(type(returned) == "table" and returned:dtype() == "float64")
        close(returned:item(), expected.returned, name .. " returned loss " .. step_index, 1e-6)
        local values = p:to_table({ flat = true })
        for index, value in ipairs(expected.parameter) do
            close(values[index], value, name .. " parameter " .. step_index .. "." .. index, 1e-6)
        end
        local state = optimizer:state_dict().states[1]
        assert(state.func_evals == expected.func_evals, name .. " func_evals mismatch")
        assert(state.n_iter == expected.n_iter, name .. " n_iter mismatch")
        close(state.t, expected.t, name .. " t mismatch", 1e-7)
        close(state.H_diag, expected.H_diag, name .. " H_diag mismatch", 1e-7)
        assert(#state.ro == #expected.ro, name .. " history length mismatch")
        for index, value in ipairs(expected.ro) do
            close(state.ro[index], value, name .. " ro " .. index, 1e-6)
        end
    end
end

-- State reload continues the historical LBFGS trajectory identically.
local case = fixture.quadratic_history
local p = tensor(case.initial):requires_grad_()
local options = {}
for key, value in pairs(case.settings) do options[key] = value end
local optimizer = sm.optim.LBFGS({ p }, options)
local closure = closure_for(optimizer, p, case)
optimizer:step(closure)
local saved_state = optimizer:state_dict()
local p2 = p:clone():detach():requires_grad_()
local restored = sm.optim.LBFGS({ p2 }, options)
restored:load_state_dict(saved_state)
local closure2 = closure_for(restored, p2, case)
local target = tensor(case.target)
local function closure_target2()
    restored:zero_grad()
    local loss = ((p2 - target) * (p2 - target)):sum()
    loss:backward()
    return loss
end
optimizer:step(closure)
restored:step(closure_target2)
check.tensor(p, { 3 }, p2:to_table({ flat = true }), 1e-9)

-- Module checkpoint integration with LBFGS.
local model = sm.nn.Linear(2, 1, { seed = 7, device = device })
local frozen = model.weight:detach():clone()
local linear_weight = model.weight
local lbfgs = sm.optim.LBFGS(model:parameters(), { lr = 0.5, max_iter = 2, history_size = 2 })
local input = tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 }, "float32")
local target_y = tensor({ 1, 2, 3 }, { 3, 1 }, "float32")
local function model_closure(opt, m)
    return function()
        opt:zero_grad()
        local loss = sm.nn.mse_loss(m(input), target_y)
        loss:backward()
        return loss
    end
end
lbfgs:step(model_closure(lbfgs, model))
local path = os.tmpname()
sm.checkpoint.save(path, { model = model, optimizer = lbfgs }, { overwrite = true })
local model2 = sm.nn.Linear(2, 1, { seed = 8, device = device })
local lbfgs2 = sm.optim.LBFGS(model2:parameters(), { lr = 0.5, max_iter = 2, history_size = 2 })
sm.checkpoint.load(path, { model = model2, optimizer = lbfgs2 })
os.remove(path)
lbfgs:step(model_closure(lbfgs, model))
lbfgs2:step(model_closure(lbfgs2, model2))
local state_a, state_b = lbfgs:state_dict().states[1], lbfgs2:state_dict().states[1]
assert(state_a.n_iter == state_b.n_iter and state_a.func_evals == state_b.func_evals)
close(state_a.H_diag, state_b.H_diag, "checkpoint H_diag", 1e-6)
close(state_a.t, state_b.t, "checkpoint t", 1e-6)
local model_parameters, restored_parameters = model:parameters(), model2:parameters()
for index, parameter in ipairs(model_parameters) do
    check.tensor(parameter:to("cpu"):reshape({ parameter:numel() }), { parameter:numel() },
        restored_parameters[index]:to("cpu"):to_table({ flat = true }), 1e-6)
end

-- Closure returning a number, automatic gradient clearing, scalar tensors, and optimal start.
local scalar = tensor({ 2 }, {}):requires_grad_()
local scalar_opt = sm.optim.LBFGS({ scalar }, { lr = 0.1, max_iter = 2 })
local calls = 0
scalar_opt:step(function()
    calls = calls + 1
    local loss = scalar * scalar
    loss:backward()
    return loss:item()
end)
assert(calls == 2 and scalar:get() < 2)
check.fails("expects a closure", function() scalar_opt:step(nil) end)
check.fails("scalar tensor or number", function()
    scalar_opt:step(function() return tensor({ 1, 2 }) end)
end)
local optimal = tensor({ 1 }):requires_grad_()
local optimal_opt = sm.optim.LBFGS({ optimal }, { max_iter = 5 })
local initial_returned = optimal_opt:step(function()
    local loss = (optimal - 1) * (optimal - 1)
    loss:backward()
    return loss
end)
close(initial_returned:item(), 0, "optimal start loss", 0)
local optimal_state = optimal_opt:state_dict().states[1]
assert(optimal_state.func_evals == 1 and optimal_state.n_iter == 0)

-- Empty parameter lists evaluate the closure and return its value.
local empty_opt = sm.optim.LBFGS({})
local empty_loss = sm.tensor({ 3 }, {})
assert(empty_opt:step(function() return empty_loss end) == empty_loss)

-- Strided view parameters update correctly without touching elements outside the view.
local base = tensor({ 0, 1, 9, 0, 2, 9 }, { 2, 3 })
local strided = base:slice(2, 1, 2):transpose(1, 2)
strided:requires_grad_()
local view_opt = sm.optim.LBFGS({ strided }, { lr = 0.25, max_iter = 2, history_size = 1 })
view_opt:step(function()
    view_opt:zero_grad()
    local loss = (strided * strided):sum()
    loss:backward()
    return loss
end)
assert(base:get(1, 3) == 9 and base:get(2, 3) == 9)
assert(math.abs(base:get(2, 2) - 2) > 1e-6 and math.abs(base:get(2, 2)) < 2)

-- Validation and failure restoration.
check.fails("does not support parameter groups", function()
    sm.optim.LBFGS({ { params = { tensor({ 1 }) } } })
end)
check.fails("dense parameter array", function() sm.optim.LBFGS({ [1] = { tensor({ 1 }) } }) end)
check.fails("parameter appears more than once", function()
    local one = tensor({ 1 })
    sm.optim.LBFGS({ one, one })
end)
check.fails("must not share storage", function()
    local whole = tensor({ 1, 2 })
    sm.optim.LBFGS({ whole, whole:slice(1, 1, 1) })
end)
check.fails("must share a device and dtype", function()
    sm.optim.LBFGS({ tensor({ 1 }), sm.tensor({ 1 }, nil, { dtype = "float32", device = device }) })
end)
check.fails("leaf tensors", function()
    local root = tensor({ 2 }):requires_grad_()
    sm.optim.LBFGS({ root * 2 })
end)
check.fails("line_search_fn must be", function()
    sm.optim.LBFGS({ tensor({ 1 }) }, { line_search_fn = "backtracking" })
end)
check.fails("history_size must be a positive exact integer", function()
    sm.optim.LBFGS({ tensor({ 1 }) }, { history_size = 0 })
end)
check.fails("maximize must be a boolean", function()
    sm.optim.LBFGS({ tensor({ 1 }) }, { maximize = 1 })
end)
local bad_opt = sm.optim.LBFGS({ tensor({ 2 }):requires_grad_() })
check.fails("closure failure", function()
    bad_opt:step(function() error("closure failure") end)
end)
check.fails("kind mismatch", function()
    local state = bad_opt:state_dict()
    state.kind = "SGD"
    bad_opt:load_state_dict(state)
end)
local ok_state = bad_opt:state_dict()
local saved = ok_state.states[1] or {}
if saved == false then
    -- no state yet; build a minimal valid state through a real step
    local p3 = tensor({ 2 }):requires_grad_()
    local o3 = sm.optim.LBFGS({ p3 })
    o3:step(function()
        local loss = p3 * p3
        loss:backward()
        return loss
    end)
    saved = o3:state_dict().states[1]
end
saved.unexpected = true
check.fails("unexpected optimizer state field", function() bad_opt:load_state_dict({ kind = "LBFGS",
    settings = bad_opt:state_dict().settings, states = { saved } }) end)

print("PASS " .. device .. " LBFGS vs PyTorch trajectories, state reload, checkpoint, closure contracts, and validation")
