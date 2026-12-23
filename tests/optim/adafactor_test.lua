-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.adafactor")

local device = arg[1] or "cpu"

local function tensor(values, shape, format)
    return sm.tensor(values, shape, { device = device, dtype = format or "float32" })
end

local function copy_shape(shape)
    local result = {}
    for index = 1, #shape do result[index] = shape[index] end
    return result
end

local function make_optimizer(case, parameters)
    if not case.groups then
        return sm.optim.Adafactor(parameters, case.settings)
    end
    local groups = {}
    for index, group in ipairs(case.groups) do
        local specification = { params = {} }
        for key, value in pairs(group.settings) do
            specification[key] = key == "eps" and { value[1], value[2] } or value
        end
        for _, parameter_index in ipairs(group.parameter_indices) do
            specification.params[#specification.params + 1] = parameters[parameter_index]
        end
        groups[index] = specification
    end
    return sm.optim.Adafactor(groups, case.settings)
end

local function expected_state_fields(record)
    local fields = {}
    for _, name in ipairs({ "variance", "row_var", "col_var" }) do
        if record[name] ~= nil then fields[#fields + 1] = name end
    end
    table.sort(fields)
    return fields
end

for _, case in ipairs(fixture.cases) do
    local format = case.dtype
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape), format):requires_grad_()
    end
    local optimizer = make_optimizer(case, parameters)
    for index = 1, #parameters do
        assert(optimizer:state_dict().states[index] == false)
    end
    local tolerance = format == "float64" and 1e-10 or 1.5e-5

    for step = 1, #case.rates do
        local gradients = {}
        for index, definition in ipairs(case.parameters) do
            gradients[index] = tensor(definition.gradients[step], copy_shape(definition.shape), format)
        end
        if step % 2 == 0 then
            for index = 1, #parameters do parameters[index].grad = gradients[index] end
            optimizer:step(case.rates[step])
        else
            optimizer:step_with_grads(gradients, case.rates[step])
        end
        local saved = optimizer:state_dict()
        for index, definition in ipairs(case.parameters) do
            local expected = definition.steps[step]
            check.tensor(parameters[index], definition.shape, expected.parameter, tolerance)
            check.tensor(gradients[index], definition.shape, definition.gradients[step],
                format == "float64" and 1e-12 or 1e-7)
            local state = saved.states[index]
            assert(state.step == expected.step, case.name .. " step count")
            local fields = expected_state_fields(expected)
            local keys = {}
            for key in pairs(state) do keys[#keys + 1] = key end
            table.sort(keys)
            assert(#keys == #fields + 1, case.name .. " state fields count")
            local field_index = 1
            for _, key in ipairs(keys) do
                if key == "step" then
                    -- checked above
                else
                    assert(key == fields[field_index], case.name .. " unexpected state field " .. key)
                    local moment = state[key]
                    assert(moment:dtype() == format and moment:device() == device)
                    check.tensor(moment, expected[key].shape, expected[key].values, tolerance)
                    field_index = field_index + 1
                end
            end
        end
    end

    -- State serialization isolation, restore, and continuation.
    local saved = optimizer:state_dict()
    saved.settings.eps[1] = 123
    assert(optimizer:state_dict().settings.eps[1] ~= 123, "saved settings must be copied")
    saved = optimizer:state_dict()
    local restored_parameters = {}
    for index, definition in ipairs(case.parameters) do
        restored_parameters[index] = parameters[index]:clone():detach()
    end
    local restored = make_optimizer(case, restored_parameters)
    restored:load_state_dict(saved)
    local continuation = {}
    for index, definition in ipairs(case.parameters) do
        local values = {}
        for element = 1, #definition.initial do values[element] = 0.05 * ((element + index) % 7 - 3) end
        continuation[index] = tensor(values, copy_shape(definition.shape), format)
    end
    local rate = case.rates[#case.rates]
    optimizer:step_with_grads(continuation, rate)
    restored:step_with_grads(continuation, rate)
    for index, definition in ipairs(case.parameters) do
        check.tensor(restored_parameters[index], definition.shape,
            parameters[index]:to_table({ flat = true }), tolerance * 4)
    end

    -- Checkpoint integration for the first (float32) case.
    if case.name == "default" then
        local path = os.tmpname()
        local target_parameters = {}
        for index, definition in ipairs(case.parameters) do
            target_parameters[index] = parameters[index]:clone():detach():requires_grad_()
        end
        local target = make_optimizer(case, target_parameters)
        sm.checkpoint.save(path, { optimizer = optimizer, parameter = parameters[1] }, { overwrite = true })
        sm.checkpoint.load(path, { optimizer = target, parameter = target_parameters[1] })
        os.remove(path)
        local next_gradients = {}
        for index, definition in ipairs(case.parameters) do
            local values = {}
            for element = 1, #definition.initial do values[element] = -0.03 * ((element + 2 * index) % 5 - 2) end
            next_gradients[index] = tensor(values, copy_shape(definition.shape), format)
        end
        optimizer:step_with_grads(next_gradients, 0.012)
        target:step_with_grads(next_gradients, 0.012)
        for index, definition in ipairs(case.parameters) do
            check.tensor(target_parameters[index], definition.shape,
                parameters[index]:to_table({ flat = true }), tolerance * 4)
        end
    end
end

-- Idle parameters, mixed rank moments, groups, and explicit learning-rate override.
local idle = tensor({ 7, 8 }, { 2 })
local vector = tensor({ 1, 2, 3 }):requires_grad_()
local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local scalar = tensor({ 4 }, {}):requires_grad_()
local optimizer = sm.optim.Adafactor({ vector, matrix, idle, scalar }, {
    lr = 0.05, beta2_decay = -0.7, eps = { false, 0.002 }, d = 1.5, weight_decay = 0.1,
})
optimizer:step()
local untouched_version = idle:version()
for _, parameter in ipairs({ vector, matrix, scalar }) do assert(parameter:version() == 0) end
local initial_state = optimizer:state_dict()
assert(initial_state.states[1] == false and initial_state.states[2] == false
    and initial_state.states[3] == false and initial_state.states[4] == false)
vector.grad = tensor({ 0.2, -0.1, 0.3 })
matrix.grad = tensor({ 0.1, 0.2, 0.3, -0.1, -0.2, -0.3 }, { 2, 3 })
scalar.grad = tensor({ 0.4 }, {})
idle.grad = nil
optimizer:step(0.02)
assert(idle:version() == untouched_version, "idle parameter must not be modified")
local rates = optimizer:state_dict()
assert(rates.settings.lr == 0.05, "step override must not mutate base settings")
assert(rates.states[1].variance:shape()[1] == 3)
assert(rates.states[2].row_var:shape()[1] == 2 and rates.states[2].row_var:shape()[2] == 1)
assert(rates.states[2].col_var:shape()[1] == 1 and rates.states[2].col_var:shape()[2] == 3)
assert(rates.states[3] == false)
assert(rates.states[4].variance:shape() ~= nil and #rates.states[4].variance:shape() == 0)
assert(rates.states[1].variance:dtype() == "float32")

-- Grouped options: explicit group overrides inherit only when unspecified.
local first, second = tensor({ 1 }):requires_grad_(), tensor({ 2 }):requires_grad_()
local grouped = sm.optim.Adafactor({
    { params = { first }, lr = 0.05, eps = { 0.01, 0.02 } },
    { params = { second } },
}, { lr = 0.02, beta2_decay = -0.8, eps = { false, 0.001 }, weight_decay = 0.1 })
grouped:step_with_grads({ tensor({ 0.5 }), tensor({ -0.2 }) }, 0.03)
local grouped_state = grouped:state_dict()
assert(grouped_state.settings.eps[1] == false and grouped_state.settings.lr == 0.02)
assert(grouped_state.groups[1].settings.lr == 0.05 and grouped_state.groups[1].settings.eps[2] == 0.02)
assert(not grouped_state.groups[1].uses_default_lr and grouped_state.groups[2].uses_default_lr)
assert(grouped_state.groups[2].settings.lr == 0.02, "step override must not mutate inherited group lr")
grouped_state.groups[2].settings.eps[2] = 9
check.fails("optimizer group 2 setting mismatch: eps", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
grouped_state.settings.eps[1] = 0.5
check.fails("optimizer setting mismatch: eps", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
grouped_state.settings.extra = true
check.fails("unknown optimizer setting: extra", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
grouped_state.states[1].extra = true
check.fails("unexpected optimizer state field", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
assert(grouped_state.states[1].variance:shape()[1] == 1)
grouped_state.states[1].variance = tensor({ 1, 2 }, { 2 })
check.fails("optimizer moment must match", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
grouped_state.groups[2].count = 2
check.fails("optimizer group 2 parameter count mismatch", function() grouped:load_state_dict(grouped_state) end)

-- Validation and error contracts.
check.fails("unknown optimizer option", function()
    sm.optim.Adafactor({ vector }, { typo = true })
end)
check.fails("Adafactor lr must be a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { lr = -1 })
end)
check.fails("Adafactor beta2_decay must be a finite non-positive number", function()
    sm.optim.Adafactor({ vector }, { beta2_decay = 0.1 })
end)
check.fails("Adafactor eps must be a dense two-element array", function()
    sm.optim.Adafactor({ vector }, { eps = 1e-3 })
end)
check.fails("Adafactor eps must be a dense two-element array", function()
    sm.optim.Adafactor({ vector }, { eps = { 1e-3 } })
end)
check.fails("Adafactor eps must be a dense two-element array", function()
    sm.optim.Adafactor({ vector }, { eps = { 1e-3, 1e-3, 1e-3 } })
end)
check.fails("Adafactor eps1 must be false or a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { eps = { -1, 1e-3 } })
end)
check.fails("Adafactor eps1 must be false or a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { eps = { true, 1e-3 } })
end)
check.fails("Adafactor eps2 must be a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { eps = { false, -1 } })
end)
check.fails("Adafactor d must be a finite number >= 1", function()
    sm.optim.Adafactor({ vector }, { d = 0.5 })
end)
check.fails("Adafactor weight_decay must be a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { weight_decay = -0.1 })
end)
check.fails("Adafactor maximize must be a boolean", function()
    sm.optim.Adafactor({ vector }, { maximize = 1 })
end)
check.fails("Adafactor lr must be a finite non-negative number", function()
    vector.grad = tensor({ 1, 2, 3 })
    optimizer:step(-0.1)
end)
check.fails("gradient shape must match parameter", function()
    optimizer:step_with_grads({ tensor({ 1, 2 }), false, false, false })
end)
assert(vector:version() == 1, "invalid step must not update parameters")

-- Eager-only execution guards and float64 state dtype.
assert(vector:version() >= 1)
local float64_parameter = sm.tensor({ 1, 2 }, { 2 }, { dtype = "float64", device = device }):requires_grad_()
local float64_optimizer = sm.optim.Adafactor({ float64_parameter }, { eps = { false, 1e-3 } })
float64_parameter.grad = sm.tensor({ 0.5, -0.5 }, { 2 }, { dtype = "float64", device = device })
float64_optimizer:step()
assert(float64_optimizer:state_dict().states[1].variance:dtype() == "float64")
check.tensor(float64_optimizer:state_dict().states[1].variance, { 2 }, { 0.25, 0.25 }, 1e-15)

print("PASS " .. device .. " Adafactor vs PyTorch trajectories, factored moments, groups, checkpoint, and validation")
