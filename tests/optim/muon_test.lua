-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.muon")

local device = arg[1] or "cpu"

local function tensor(values, shape, format)
    return sm.tensor(values, shape, { device = device, dtype = format or "float32" })
end

local function copy_shape(shape)
    local result = {}
    for index = 1, #shape do result[index] = shape[index] end
    return result
end

local function copy_table(value)
    if type(value) ~= "table" then return value end
    local result = {}
    for key, item in pairs(value) do result[key] = copy_table(item) end
    return result
end

local function make_optimizer(case, parameters)
    if not case.groups then
        return sm.optim.Muon(parameters, copy_table(case.options))
    end
    local specs = {}
    for index, group in ipairs(case.groups) do
        local specification = { params = {} }
        for key, value in pairs(group.settings) do specification[key] = copy_table(value) end
        for _, parameter_index in ipairs(group.parameter_indices) do
            specification.params[#specification.params + 1] = parameters[parameter_index]
        end
        specs[index] = specification
    end
    return sm.optim.Muon(specs, copy_table(case.options))
end

local tolerance = device == "cuda" and 3e-4 or 4e-5

for _, case in ipairs(fixture.cases) do
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape)):requires_grad_()
    end
    local optimizer = make_optimizer(case, parameters)
    assert(optimizer:state_dict().kind == "Muon")
    for index = 1, #parameters do
        assert(optimizer:state_dict().states[index] == false, case.name .. " initial state")
    end
    for step_index = 1, #case.parameters[1].gradients do
        local gradients = {}
        for index, definition in ipairs(case.parameters) do
            gradients[index] = tensor(definition.gradients[step_index], copy_shape(definition.shape))
        end
        if step_index % 2 == 1 then
            optimizer:step_with_grads(gradients)
        else
            for index = 1, #parameters do parameters[index].grad = gradients[index] end
            optimizer:step()
        end
        local saved = optimizer:state_dict()
        for index, definition in ipairs(case.parameters) do
            local expected = definition.steps[step_index]
            check.tensor(parameters[index], definition.shape, expected.parameter, tolerance)
            local state = saved.states[index]
            assert(state.step == expected.step, case.name .. " step count")
            local keys = {}
            for key in pairs(state) do keys[#keys + 1] = key end
            table.sort(keys)
            assert(#keys == 2 and keys[1] == "momentum_buffer" and keys[2] == "step",
                case.name .. " state fields")
            local buffer = state.momentum_buffer
            assert(buffer:dtype() == "float32" and buffer:device() == device)
            check.tensor(buffer, expected.momentum_buffer.shape, expected.momentum_buffer.values, tolerance)
        end
    end
end

-- Serialization isolation, restore, continuation, and checkpoint round trip.
local base = fixture.cases[1]
local function build_case_parameters(case)
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape)):requires_grad_()
    end
    return parameters
end
local serial_parameters = build_case_parameters(base)
local serial_optimizer = make_optimizer(base, serial_parameters)
local first_gradients = { tensor(base.parameters[1].gradients[1], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(first_gradients)
local saved = serial_optimizer:state_dict()
saved.settings.ns_coefficients[1] = 99
assert(serial_optimizer:state_dict().settings.ns_coefficients[1] == 3.4445,
    "saved coefficient table must be copied")
saved = serial_optimizer:state_dict()
saved.settings.ns_coefficients[1] = 99
check.fails("Muon setting mismatch: ns_coefficients", function()
    serial_optimizer:load_state_dict(saved)
end)
saved = serial_optimizer:state_dict()
saved.settings.extra = true
check.fails("unknown optimizer setting: extra", function()
    serial_optimizer:load_state_dict(saved)
end)
saved = serial_optimizer:state_dict()
saved.states[1].extra = true
check.fails("unexpected optimizer state field", function()
    serial_optimizer:load_state_dict(saved)
end)
saved = serial_optimizer:state_dict()
saved.states[1].momentum_buffer = tensor({ 1, 2, 3 }, { 3 })
check.fails("optimizer moment must match", function()
    serial_optimizer:load_state_dict(saved)
end)
saved = serial_optimizer:state_dict()
local restored_parameters = { serial_parameters[1]:clone():detach():requires_grad_() }
local restored = make_optimizer(base, restored_parameters)
restored:load_state_dict(saved)
local second_gradients = { tensor(base.parameters[1].gradients[2], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(second_gradients)
restored:step_with_grads(second_gradients)
check.tensor(restored_parameters[1], base.parameters[1].shape,
    serial_parameters[1]:to_table({ flat = true }), tolerance * 4)

local path = os.tmpname()
local checkpoint_target = build_case_parameters(base)
local target_optimizer = make_optimizer(base, checkpoint_target)
sm.checkpoint.save(path, { optimizer = serial_optimizer, parameter = serial_parameters[1] }, { overwrite = true })
sm.checkpoint.load(path, { optimizer = target_optimizer, parameter = checkpoint_target[1] })
os.remove(path)
local third_gradients = { tensor(base.parameters[1].gradients[1], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(third_gradients, 0.01)
target_optimizer:step_with_grads(third_gradients, 0.01)
check.tensor(checkpoint_target[1], base.parameters[1].shape,
    serial_parameters[1]:to_table({ flat = true }), tolerance * 4)

-- Parameter groups, explicit learning-rate overrides, and independence.
local first = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
local second = tensor({ 2, 1, 0, -1 }, { 2, 2 }):requires_grad_()
local first_goal = first:clone():detach():requires_grad_()
local second_goal = second:clone():detach():requires_grad_()
local grouped = sm.optim.Muon({
    { params = { first }, lr = 0.01, ns_steps = 2 },
    { params = { second }, momentum = 0.7 },
}, { lr = 0.02, weight_decay = 0.05 })
local independent_first = sm.optim.Muon({ first_goal }, { lr = 0.01, weight_decay = 0.05, ns_steps = 2 })
local independent_second = sm.optim.Muon({ second_goal }, { lr = 0.02, weight_decay = 0.05, momentum = 0.7 })
local grad_first = tensor({ 0.2, -0.1, 0.3, 0.4 }, { 2, 2 })
local grad_second = tensor({ 0.1, 0.2, -0.3, 0.4 }, { 2, 2 })
for step = 1, 3 do
    local rate = step == 2 and 0.03 or nil
    grouped:step_with_grads({ grad_first, grad_second }, rate)
    independent_first:step_with_grads({ grad_first })
    independent_second:step_with_grads({ grad_second }, rate)
    check.tensor(first, { 2, 2 }, first_goal:to_table({ flat = true }), 1e-6)
    check.tensor(second, { 2, 2 }, second_goal:to_table({ flat = true }), 1e-6)
end
local grouped_state = grouped:state_dict()
assert(grouped_state.groups[1].settings.lr == 0.01 and grouped_state.groups[1].settings.ns_steps == 2)
assert(grouped_state.groups[2].settings.momentum == 0.7 and grouped_state.groups[2].uses_default_lr)
assert(grouped_state.settings.lr == 0.02, "step override must not mutate base settings")

-- Validation contracts.
local square = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
check.fails("Muon only supports 2D parameters", function()
    sm.optim.Muon({ tensor({ 1, 2 }, { 2 }):requires_grad_() })
end)
check.fails("Muon only supports 2D parameters", function()
    sm.optim.Muon({ { params = { tensor({ 1, 2, 3, 4 }, { 2, 2, 1 }):requires_grad_() } } })
end)
check.fails("unknown optimizer option: typo", function()
    sm.optim.Muon({ square }, { typo = true })
end)
check.fails("Muon lr must be a finite non-negative number", function()
    sm.optim.Muon({ square }, { lr = -1 })
end)
check.fails("Muon weight_decay must be a finite non-negative number", function()
    sm.optim.Muon({ square }, { weight_decay = -0.1 })
end)
check.fails("Muon momentum must be a finite non-negative number", function()
    sm.optim.Muon({ square }, { momentum = -0.1 })
end)
check.fails("Muon nesterov must be a boolean", function()
    sm.optim.Muon({ square }, { nesterov = 1 })
end)
check.fails("Muon adjust_lr_fn must be original, match_rms_adamw, or spectral_unclamped", function()
    sm.optim.Muon({ square }, { adjust_lr_fn = "other" })
end)
check.fails("Muon eps must be a positive finite number", function()
    sm.optim.Muon({ square }, { eps = 0 })
end)
check.fails("Muon ns_steps must be an integer in [1, 99]", function()
    sm.optim.Muon({ square }, { ns_steps = 0 })
end)
check.fails("Muon ns_steps must be an integer in [1, 99]", function()
    sm.optim.Muon({ square }, { ns_steps = 100 })
end)
check.fails("Muon ns_coefficients must be a dense three-element array", function()
    sm.optim.Muon({ square }, { ns_coefficients = { 1, 2 } })
end)
check.fails("Muon ns_coefficients must contain finite numbers", function()
    sm.optim.Muon({ square }, { ns_coefficients = { 1, 0 / 0, 2 } })
end)
check.fails("Muon ns_coefficients must be a dense three-element array", function()
    sm.optim.Muon({ square }, { ns_coefficients = "bad" })
end)
check.fails("gradient shape must match parameter", function()
    local optimizer = sm.optim.Muon({ square })
    optimizer:step_with_grads({ tensor({ 1, 2, 3 }, { 3 }) })
end)
check.fails("Muon lr must be a finite non-negative number", function()
    local optimizer = sm.optim.Muon({ square })
    optimizer:step_with_grads({ tensor({ 1, 2, 3, 4 }, { 2, 2 }) }, -0.1)
end)

print("PASS " .. device .. " Muon vs PyTorch trajectories, bfloat16 NS, groups, checkpoint, and validation")
