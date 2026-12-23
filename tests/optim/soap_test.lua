-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.soap")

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

local function flatten(value)
    local result = {}
    local function walk(item)
        if type(item) == "table" then
            for index = 1, #item do walk(item[index]) end
        else
            result[#result + 1] = tonumber(item)
        end
    end
    walk(value:to_table())
    return result
end

local function make_optimizer(case, parameters)
    if not case.groups then
        return sm.optim.SOAP(parameters, copy_table(case.options))
    end
    local specifications = {}
    for index, group in ipairs(case.groups) do
        local specification = { params = {} }
        for _, parameter_index in ipairs(group.parameter_indices) do
            specification.params[#specification.params + 1] = parameters[parameter_index]
        end
        for key, value in pairs(group.settings or {}) do specification[key] = copy_table(value) end
        specifications[index] = specification
    end
    return sm.optim.SOAP(specifications, copy_table(case.options))
end

local tolerance = device == "cuda" and 2e-4 or 5e-5

for _, case in ipairs(fixture.cases) do
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape)):requires_grad_()
    end
    local optimizer = make_optimizer(case, parameters)
    assert(optimizer:state_dict().kind == "SOAP")
    for index = 1, #parameters do
        assert(optimizer:state_dict().states[index] == false, case.name .. " initial state")
    end
    for step_index = 1, #case.steps do
        local gradients = {}
        for index, definition in ipairs(case.parameters) do
            gradients[index] = tensor(case.gradients[step_index][index], copy_shape(definition.shape))
        end
        if step_index % 2 == 1 then
            optimizer:step_with_grads(gradients)
        else
            for index = 1, #parameters do parameters[index].grad = gradients[index] end
            optimizer:step()
        end
        local saved = optimizer:state_dict()
        for index, definition in ipairs(case.parameters) do
            local expected = case.steps[step_index].parameter[index]
            check.tensor(parameters[index], definition.shape, expected.values, tolerance)
            local state = saved.states[index]
            local expected_state = case.steps[step_index].states[index]
            assert(state.step == expected_state.step + 1, case.name .. " step count")
            assert(state.exp_avg:dtype() == "float32" and state.exp_avg:device() == device)
            assert(state.exp_avg_sq:dtype() == "float32" and state.exp_avg_sq:device() == device)
            local matrix_index = 0
            for _, expected_gg in ipairs(expected_state.gg) do
                if next(expected_gg) ~= nil then
                    matrix_index = matrix_index + 1
                    local got = state.gg[matrix_index]
                    assert(got:dtype() == "float32" and got:device() == device)
                    check.tensor(got, expected_gg.shape, expected_gg.values, tolerance * 4)
                    local q = state.q[matrix_index]
                    assert(q:dtype() == "float32" and q:device() == device)
                    assert(q:shape()[1] == expected_gg.shape[1] and q:shape()[2] == expected_gg.shape[1])
                end
            end
            assert(matrix_index == #(state.gg or {}), case.name .. " GG count")
            assert(matrix_index == #(state.q or {}), case.name .. " Q count")
        end
    end
end

-- State serialization isolation, restore, continuation, and checkpoint round trip.
local base = fixture.cases[1]
local function build_parameters(case)
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape)):requires_grad_()
    end
    return parameters
end
local serial_parameters = build_parameters(base)
local serial_optimizer = make_optimizer(base, serial_parameters)
local first_gradients = { tensor(base.gradients[1][1], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(first_gradients)
local saved = serial_optimizer:state_dict()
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
saved.states[1].gg[1] = tensor({ 1 }, { 1, 1 })
check.fails("optimizer moment must match", function()
    serial_optimizer:load_state_dict(saved)
end)
saved = serial_optimizer:state_dict()
local restored_parameters = { serial_parameters[1]:clone():detach():requires_grad_() }
local restored = make_optimizer(base, restored_parameters)
restored:load_state_dict(saved)
local second_gradients = { tensor(base.gradients[2][1], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(second_gradients)
restored:step_with_grads(second_gradients)
check.tensor(restored_parameters[1], base.parameters[1].shape,
    serial_parameters[1]:to_table({ flat = true }), tolerance * 4)

local path = os.tmpname()
local checkpoint_parameters = build_parameters(base)
local checkpoint_optimizer = make_optimizer(base, checkpoint_parameters)
sm.checkpoint.save(path, { optimizer = serial_optimizer, parameter = serial_parameters[1] }, { overwrite = true })
sm.checkpoint.load(path, { optimizer = checkpoint_optimizer, parameter = checkpoint_parameters[1] })
os.remove(path)
local third_gradients = { tensor(base.gradients[3][1], copy_shape(base.parameters[1].shape)) }
serial_optimizer:step_with_grads(third_gradients, 0.01)
checkpoint_optimizer:step_with_grads(third_gradients, 0.01)
check.tensor(checkpoint_parameters[1], base.parameters[1].shape,
    serial_parameters[1]:to_table({ flat = true }), tolerance * 4)
assert(checkpoint_optimizer:state_dict().states[1].step
    == serial_optimizer:state_dict().states[1].step, "SOAP checkpoint step")

-- 1D preconditioner, FP64, empty tensors, and option validation.
local vector = tensor({ 0.2, -0.3, 0.4 }, { 3 }):requires_grad_()
local vector_optimizer = sm.optim.SOAP({ vector }, {
    precondition_1d = true, precondition_frequency = 2, weight_decay = 0,
})
for step = 1, 3 do
    vector_optimizer:step_with_grads({ tensor({ 0.1 * step, -0.2, 0.3 }, { 3 }) })
    local values = flatten(vector)
    for index = 1, #values do assert(values[index] == values[index]) end
end
local vector_state = vector_optimizer:state_dict().states[1]
assert(vector_state.gg[1]:shape()[1] == 3 and vector_state.q[1]:shape()[2] == 3,
    "SOAP precondition_1d state shapes")
local vector_snapshot = vector:clone():detach():requires_grad_()
local vector_restore = sm.optim.SOAP({ vector_snapshot }, {
    precondition_1d = true, precondition_frequency = 2, weight_decay = 0,
})
vector_restore:load_state_dict(vector_optimizer:state_dict())
local vector_next = { tensor({ 0.4, 0.1, -0.2 }, { 3 }) }
vector_optimizer:step_with_grads(vector_next)
vector_restore:step_with_grads({ tensor({ 0.4, 0.1, -0.2 }, { 3 }) })
check.tensor(vector_snapshot, { 3 }, flatten(vector), tolerance * 4)

local double = tensor({ 0.5, -0.2, 0.1, 0.4 }, { 2, 2 }, "float64"):requires_grad_()
local double_optimizer = sm.optim.SOAP({ double }, { precondition_frequency = 2 })
for _ = 1, 2 do
    double_optimizer:step_with_grads({ tensor({ 0.3, -0.4, 0.2, 0.1 }, { 2, 2 }, "float64") })
end
assert(double:dtype() == "float64" and double_optimizer:state_dict().states[1].exp_avg:dtype() == "float64",
    "SOAP float64 state dtype")

local empty = sm.zeros({ 0 }, { dtype = "float32", device = device }):requires_grad_()
local empty_optimizer = sm.optim.SOAP({ empty })
for _ = 1, 2 do
    empty_optimizer:step_with_grads({ sm.zeros({ 0 }, { dtype = "float32", device = device }) })
end
assert(empty_optimizer:state_dict().states[1].step == 2, "SOAP empty tensor state")
assert(empty_optimizer:state_dict().states[1].gg == nil, "SOAP empty tensor has no factors")

local good_parameter = tensor({ 1, 2 }, { 2 }):requires_grad_()
check.fails("SOAP only supports 1D and 2D parameters", function()
    sm.optim.SOAP({ tensor({ 1, 2, 3, 4 }, { 1, 2, 2 }):requires_grad_() })
end)
check.fails("unknown optimizer option: typo", function()
    sm.optim.SOAP({ good_parameter }, { typo = true })
end)
check.fails("SOAP betas must be a dense two-element array", function()
    sm.optim.SOAP({ good_parameter }, { betas = { 0.9 } })
end)
check.fails("SOAP betas must be in [0, 1)", function()
    sm.optim.SOAP({ good_parameter }, { betas = { 0.9, 1 } })
end)
check.fails("SOAP betas cannot be combined with beta1 or beta2", function()
    sm.optim.SOAP({ good_parameter }, { betas = { 0.9, 0.9 }, beta1 = 0.8 })
end)
check.fails("SOAP lr must be a finite non-negative number", function()
    sm.optim.SOAP({ good_parameter }, { lr = -1 })
end)
check.fails("SOAP shampoo_beta must be -1 or in [0, 1)", function()
    sm.optim.SOAP({ good_parameter }, { shampoo_beta = 1 })
end)
check.fails("SOAP eps must be a positive finite number", function()
    sm.optim.SOAP({ good_parameter }, { eps = 0 })
end)
check.fails("SOAP precondition_frequency must be a positive integer", function()
    sm.optim.SOAP({ good_parameter }, { precondition_frequency = 0 })
end)
check.fails("SOAP max_precond_dim must be a positive integer", function()
    sm.optim.SOAP({ good_parameter }, { max_precond_dim = 1.5 })
end)
check.fails("SOAP precondition_1d must be a boolean", function()
    sm.optim.SOAP({ good_parameter }, { precondition_1d = 1 })
end)
check.fails("SOAP merge_dims=true is not supported", function()
    sm.optim.SOAP({ good_parameter }, { merge_dims = true })
end)

print("PASS " .. device .. " SOAP vs reference trajectories, eigenbases, groups, checkpoint, and validation")
