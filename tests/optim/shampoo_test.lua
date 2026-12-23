-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.shampoo")
local advanced_fixture = require("tests.fixtures.shampoo_advanced")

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
    local result = {}
    for key, item in pairs(value) do result[key] = item end
    return result
end

local function fields_for(settings, shape)
    local fields = {}
    if settings.beta1 > 0 and (#shape > 0 or true) then fields.filtered_grad = true end
    if settings.grafting == "adagrad" or settings.grafting == "rmsprop" or settings.grafting == "adam" then
        fields.graft_second_moment = true
    end
    return fields
end

local function expect_factors(actual, expected, label, tolerance, relative)
    relative = relative or 0
    assert(type(actual) == "table" and #actual == #expected, label .. " length")
    for index = 1, #expected do
        local spec = expected[index]
        local value = actual[index]
        assert(value ~= nil and (value:dtype() == "float32" or value:dtype() == "float64"),
            label .. " tensor dtype")
        local scale = 1
        for _, item in ipairs(spec.values) do
            if math.abs(item) > scale then scale = math.abs(item) end
        end
        check.tensor(value, spec.shape, spec.values, tolerance + scale * relative)
    end
end

local function all_cases()
    local cases = {}
    for _, source in ipairs({ fixture, advanced_fixture }) do
        for _, case in ipairs(source.cases) do cases[#cases + 1] = case end
    end
    return cases
end

for _, case in ipairs(all_cases()) do
    local format = case.dtype
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape), format):requires_grad_()
    end
    local optimizer = sm.optim.Shampoo(parameters, copy_table(case.settings))
    for index = 1, #parameters do
        assert(optimizer:state_dict().states[index] == false)
    end
    local tolerance = format == "float64" and 2e-7 or 3e-4
    local factor_tolerance = format == "float64" and 2e-7 or 3e-4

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
            expect_factors(state.factor_matrices, expected.factor_matrices,
                case.name .. " factor_matrices", factor_tolerance)
            expect_factors(state.inv_factor_matrices, expected.inv_factor_matrices,
                case.name .. " inv_factor_matrices", factor_tolerance,
                format == "float64" and 1e-5 or 5e-3)
            local filtered = case.settings.beta1 > 0
            if filtered then
                assert(state.filtered_grad ~= nil, case.name .. " filtered_grad missing")
                assert(state.filtered_grad:dtype() == format)
                assert(#state.filtered_grad:shape() == #definition.shape)
            else
                assert(state.filtered_grad == nil, case.name .. " unexpected filtered_grad")
            end
            local grafted = case.settings.grafting == "adagrad"
                or case.settings.grafting == "rmsprop" or case.settings.grafting == "adam"
            if grafted then
                assert(state.graft_second_moment ~= nil, case.name .. " graft_second_moment missing")
                assert(state.graft_second_moment:dtype() == format)
                assert(#state.graft_second_moment:shape() == #definition.shape)
            else
                assert(state.graft_second_moment == nil, case.name .. " unexpected graft_second_moment")
            end
        end
    end

    -- State serialization isolation, direct restore, continuation, and checkpoint.
    local saved = optimizer:state_dict()
    saved.settings.lr = 123
    assert(optimizer:state_dict().settings.lr ~= 123, "saved settings must be copied")
    saved = optimizer:state_dict()
    local restored_parameters = {}
    for index, definition in ipairs(case.parameters) do
        restored_parameters[index] = parameters[index]:clone():detach()
    end
    local restored = sm.optim.Shampoo(restored_parameters, copy_table(case.settings))
    restored:load_state_dict(saved)
    local continuation = {}
    for index, definition in ipairs(case.parameters) do
        local values = {}
        for element = 1, #definition.initial do values[element] = 0.05 * ((element + index) % 5 - 2) end
        continuation[index] = tensor(values, copy_shape(definition.shape), format)
    end
    local rate = case.rates[#case.rates]
    optimizer:step_with_grads(continuation, rate)
    restored:step_with_grads(continuation, rate)
    for index, definition in ipairs(case.parameters) do
        check.tensor(restored_parameters[index], definition.shape,
            parameters[index]:to_table({ flat = true }), tolerance * 4)
    end

    if case.name == "classic" then
        local path = os.tmpname()
        local target_parameters = {}
        for index, definition in ipairs(case.parameters) do
            target_parameters[index] = parameters[index]:clone():detach():requires_grad_()
        end
        local target = sm.optim.Shampoo(target_parameters, copy_table(case.settings))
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

-- Parameter groups inherit settings and match independent optimizers exactly.
local first = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
local second = tensor({ 2, 1, 0, -1, -2, 1 }, { 2, 3 }):requires_grad_()
local first_goal = first:clone():detach():requires_grad_()
local second_goal = second:clone():detach():requires_grad_()
local group_settings_one = {
    lr = 0.05, beta1 = 0.8, beta2 = 0.95, epsilon = 1e-4, weight_decay = 0.1,
    precondition_frequency = 2, start_preconditioning_step = 2, max_preconditioner_dim = 2,
    grafting = "none",
}
local group_settings_two = {
    lr = 0.02, beta1 = 0.7, beta2 = 1.0, epsilon = 1e-4, weight_decay = 0,
    precondition_frequency = 2, start_preconditioning_step = 2, grafting = "sgd",
}
local grouped = sm.optim.Shampoo({
    { params = { first }, lr = 0.05, beta1 = 0.8, beta2 = 0.95, weight_decay = 0.1,
      max_preconditioner_dim = 2 },
    { params = { second }, grafting = "sgd" },
}, {
    lr = 0.02, beta1 = 0.7, beta2 = 1.0, epsilon = 1e-4, weight_decay = 0,
    precondition_frequency = 2, start_preconditioning_step = 2, grafting = "none",
})
local independent_one = sm.optim.Shampoo({ first_goal }, group_settings_one)
local independent_two = sm.optim.Shampoo({ second_goal }, group_settings_two)
local grad_first = tensor({ 0.2, -0.1, 0.3, 0.4 }, { 2, 2 })
local grad_second = tensor({ 0.1, 0.2, -0.3, 0.4, -0.5, 0.6 }, { 2, 3 })
for step = 1, 3 do
    local rate = step == 2 and 0.03 or nil
    grouped:step_with_grads({ grad_first, grad_second }, rate)
    independent_one:step_with_grads({ grad_first })
    independent_two:step_with_grads({ grad_second }, rate)
    check.tensor(first, { 2, 2 }, first_goal:to_table({ flat = true }), 1e-6)
    check.tensor(second, { 2, 3 }, second_goal:to_table({ flat = true }), 1e-6)
end
local grouped_state = grouped:state_dict()
assert(grouped_state.groups[1].settings.lr == 0.05 and grouped_state.groups[1].settings.max_preconditioner_dim == 2)
assert(grouped_state.groups[2].settings.grafting == "sgd" and grouped_state.groups[2].settings.precondition_frequency == 2)
assert(not grouped_state.groups[1].uses_default_lr and grouped_state.groups[2].uses_default_lr)
grouped_state.groups[2].settings.epsilon = 9
check.fails("optimizer group 2 setting mismatch: epsilon", function() grouped:load_state_dict(grouped_state) end)
grouped_state = grouped:state_dict()
grouped_state.settings.extra = true
check.fails("unknown optimizer setting: extra", function() grouped:load_state_dict(grouped_state) end)

-- State validation and rollback.
local validation_optimizer = sm.optim.Shampoo({ tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_() })
local validation_parameter = validation_optimizer:parameters()[1]
validation_parameter.grad = tensor({ 0.1, 0.2, 0.3, 0.4 }, { 2, 2 })
validation_optimizer:step()
local valid_state = validation_optimizer:state_dict()
valid_state.states[1].extra = true
check.fails("unexpected optimizer state field", function() validation_optimizer:load_state_dict(valid_state) end)
valid_state = validation_optimizer:state_dict()
valid_state.states[1].factor_matrices = { tensor({ 1, 2 }, { 2 }) }
check.fails("optimizer moment list length mismatch", function() validation_optimizer:load_state_dict(valid_state) end)
valid_state = validation_optimizer:state_dict()
valid_state.states[1].factor_matrices[1] = tensor({ 1, 2, 3, 4 }, { 1, 4 })
check.fails("optimizer moment must match", function() validation_optimizer:load_state_dict(valid_state) end)
valid_state = validation_optimizer:state_dict()
valid_state.states[1].factor_matrices[1] = tensor({ 1, 2, 3, 4 }, { 2, 2 }, "float64")
check.fails("optimizer moment must match", function() validation_optimizer:load_state_dict(valid_state) end)
local before_bad = validation_parameter:clone()
check.fails("gradient shape must match parameter", function()
    validation_optimizer:step_with_grads({ tensor({ 1, 2, 3 }) })
end)
check.tensor(validation_parameter, { 2, 2 }, before_bad:to_table({ flat = true }), 0)

-- Idle and empty parameters, explicit learning-rate overrides, scalar updates.
local idle = tensor({ 3, 4 }, { 2 })
local active = tensor({ 1, 2, 3 }):requires_grad_()
local empty = sm.tensor({}, { 0 }, { device = device }):requires_grad_()
local idle_optimizer = sm.optim.Shampoo({ idle, active, empty }, { lr = 0.05 })
idle_optimizer:step()
assert(idle:version() == 0 and active:version() == 0 and empty:version() == 0)
local idle_state = idle_optimizer:state_dict()
assert(idle_state.states[1] == false and idle_state.states[2] == false and idle_state.states[3] == false)
active.grad = tensor({ 1, -1, 2 })
empty.grad = sm.tensor({}, { 0 }, { device = device })
idle_optimizer:step(0.02)
assert(idle:version() == 0)
assert(idle_optimizer:state_dict().states[1] == false)
assert(idle_optimizer:state_dict().states[2].step == 1)
assert(idle_optimizer:state_dict().states[3].step == 1)
assert(idle_optimizer:state_dict().states[3].factor_matrices == nil)
assert(idle_optimizer:state_dict().settings.lr == 0.05, "step override must not mutate base settings")

-- Validation contracts.
local probe = tensor({ 1, 2 }):requires_grad_()
check.fails("unknown optimizer option", function() sm.optim.Shampoo({ probe }, { typo = true }) end)
check.fails("Shampoo lr must be a finite non-negative number", function() sm.optim.Shampoo({ probe }, { lr = -1 }) end)
check.fails("Shampoo beta1 must be in [0, 1)", function() sm.optim.Shampoo({ probe }, { beta1 = 1 }) end)
check.fails("Shampoo beta2 must be in [0, 1]", function() sm.optim.Shampoo({ probe }, { beta2 = 1.1 }) end)
check.fails("Shampoo beta3 must be -1 or in [0, 1)", function() sm.optim.Shampoo({ probe }, { beta3 = 1 }) end)
check.fails("Shampoo epsilon must be a positive finite number", function() sm.optim.Shampoo({ probe }, { epsilon = 0 }) end)
check.fails("Shampoo weight_decay must be a finite non-negative number", function()
    sm.optim.Shampoo({ probe }, { weight_decay = -0.1 })
end)
check.fails("Shampoo weight_decay_type must be 'l2', 'decoupled', 'corrected', or 'independent'", function()
    sm.optim.Shampoo({ probe }, { weight_decay_type = "other" })
end)
check.fails("Shampoo max_preconditioner_dim must be a positive integer", function()
    sm.optim.Shampoo({ probe }, { max_preconditioner_dim = 0 })
end)
check.fails("Shampoo precondition_frequency must be a positive integer", function()
    sm.optim.Shampoo({ probe }, { precondition_frequency = 0 })
end)
check.fails("Shampoo start_preconditioning_step must be -1 or at least precondition_frequency", function()
    sm.optim.Shampoo({ probe }, { precondition_frequency = 2, start_preconditioning_step = 1 })
end)
check.fails("Shampoo use_bias_correction must be a boolean", function()
    sm.optim.Shampoo({ probe }, { use_bias_correction = 1 })
end)
check.fails("Shampoo inverse_exponent must be false or a positive finite number", function()
    sm.optim.Shampoo({ probe }, { inverse_exponent = 0 })
end)
check.fails("Shampoo grafting must be", function()
    sm.optim.Shampoo({ probe }, { grafting = "other" })
end)
check.fails("Shampoo grafting_epsilon must be a positive finite number", function()
    sm.optim.Shampoo({ probe }, { grafting_epsilon = 0 })
end)
check.fails("Shampoo grafting_beta2 must be in (0, 1]", function()
    sm.optim.Shampoo({ probe }, { grafting_beta2 = 0 })
end)
check.fails("Shampoo lr must be a finite non-negative number", function()
    probe.grad = tensor({ 1, 2 })
    validation_optimizer:step(-0.1)
end)
assert(validation_optimizer:state_dict().states[1].step == 1)

do
    local advanced_probe = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    check.fails("Shampoo use_dimension_normalization must be a boolean", function()
        sm.optim.Shampoo({ advanced_probe }, { use_dimension_normalization = 1 })
    end)
    check.fails("Shampoo use_trace_scaling must be a boolean", function()
        sm.optim.Shampoo({ advanced_probe }, { use_trace_scaling = 1 })
    end)
    check.fails("Shampoo trace_scaling_exponent must be in (0, 1] when use_trace_scaling is enabled", function()
        sm.optim.Shampoo({ advanced_probe }, { use_trace_scaling = true, trace_scaling_exponent = 0 })
    end)
    check.fails("Shampoo trace_scaling_exponent must be in (0, 1] when use_trace_scaling is enabled", function()
        sm.optim.Shampoo({ advanced_probe }, { use_trace_scaling = true, trace_scaling_exponent = 1.5 })
    end)
    check.fails("Shampoo inverse_exponent_override must be a plain table", function()
        sm.optim.Shampoo({ advanced_probe }, { inverse_exponent_override = "bad" })
    end)
    check.fails("Shampoo inverse_exponent_override order keys must be positive exact integers", function()
        sm.optim.Shampoo({ advanced_probe }, { inverse_exponent_override = { [0] = 1.0 } })
    end)
    check.fails("Shampoo inverse_exponent_override dimensions must be in 1..2", function()
        sm.optim.Shampoo({ advanced_probe }, { inverse_exponent_override = { [2] = { [3] = 0.2 } } })
    end)
    check.fails("Shampoo inverse_exponent_override exponents must be finite non-negative numbers", function()
        sm.optim.Shampoo({ advanced_probe }, { inverse_exponent_override = { [2] = { [1] = -0.2 } } })
    end)
    check.fails("Shampoo inverse_exponent and inverse_exponent_override cannot be combined", function()
        sm.optim.Shampoo({ advanced_probe }, { inverse_exponent = 0.5, inverse_exponent_override = { [2] = 0.5 } })
    end)
    check.fails("Shampoo peak_lr must be a finite non-negative number", function()
        sm.optim.Shampoo({ advanced_probe }, { peak_lr = -1 })
    end)
    check.fails("Shampoo peak_lr must be positive when weight_decay_type is 'corrected' or 'independent'", function()
        sm.optim.Shampoo({ advanced_probe }, { lr = 0, weight_decay = 0.1, weight_decay_type = "corrected" })
    end)
    check.fails("Shampoo peak_lr must be positive when weight_decay_type is 'corrected' or 'independent'", function()
        sm.optim.Shampoo({ advanced_probe }, { lr = 0.1, peak_lr = 0, weight_decay = 0.1, weight_decay_type = "independent" })
    end)
    check.fails("Shampoo target_parameter_dimensionality must be false or a positive exact integer", function()
        sm.optim.Shampoo({ advanced_probe }, { target_parameter_dimensionality = 0 })
    end)
    check.fails("Shampoo target_parameter_dimensionality must be false or a positive exact integer", function()
        sm.optim.Shampoo({ advanced_probe }, { target_parameter_dimensionality = 1.5 })
    end)
    local configured = sm.optim.Shampoo({ advanced_probe }, {
        lr = 0.1, use_trace_scaling = true, trace_scaling_exponent = 0.7,
        inverse_exponent_override = { [2] = { [1] = 0.0, [2] = 0.25 } },
        target_parameter_dimensionality = 2,
    })
    local saved = configured:state_dict()
    saved.settings.inverse_exponent_override[2][1] = 9
    assert(configured:state_dict().settings.inverse_exponent_override[2][1] == 0,
        "Shampoo nested settings must be deep-copied")
end

print("PASS " .. device .. " Shampoo vs Meta trajectories, trace scaling, dimension normalization, exponent overrides, corrected/independent decay, dimensionality merging, factors, blocking, grafting, groups, checkpoint, and validation")
