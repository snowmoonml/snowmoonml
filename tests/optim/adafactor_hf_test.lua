-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.adafactor_hf")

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
        return sm.optim.Adafactor(parameters, copy_table(case.options))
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
    return sm.optim.Adafactor(specs, copy_table(case.options))
end

local function expected_state_fields(record)
    local fields = {}
    for _, name in ipairs({ "variance", "row_var", "col_var", "exp_avg" }) do
        if record[name] ~= nil then fields[#fields + 1] = name end
    end
    table.sort(fields)
    return fields
end

for _, case in ipairs(fixture.cases) do
    local format = case.dtype
    local tolerance = format == "float64" and 1e-10 or 1.5e-5
    local parameters = {}
    for index, definition in ipairs(case.parameters) do
        parameters[index] = tensor(definition.initial, copy_shape(definition.shape), format):requires_grad_()
    end
    local optimizer = make_optimizer(case, parameters)
    local saved_settings = optimizer:state_dict().settings
    assert(saved_settings.compat == "huggingface", case.name .. " should use HuggingFace mode")
    for index = 1, #parameters do
        assert(optimizer:state_dict().states[index] == false, case.name .. " state false " .. index .. " got " .. tostring(optimizer:state_dict().states[index]))
    end

    for step_index = 1, #case.parameters[1].gradients do
        local gradients = {}
        for index, definition in ipairs(case.parameters) do
            gradients[index] = tensor(definition.gradients[step_index], copy_shape(definition.shape), format)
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
            local fields = expected_state_fields(expected)
            local keys = {}
            for key in pairs(state) do keys[#keys + 1] = key end
            table.sort(keys)
            assert(#keys == #fields + 1, case.name .. " state fields count")
            local field_index = 1
            for _, key in ipairs(keys) do
                if key ~= "step" then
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
        restored_parameters[index] = parameters[index]:clone():detach():requires_grad_()
    end
    local restored = make_optimizer(case, restored_parameters)
    restored:load_state_dict(saved)
    local continuation = {}
    for index, definition in ipairs(case.parameters) do
        local values = {}
        for element = 1, #definition.initial do values[element] = 0.05 * ((element + index) % 7 - 3) end
        continuation[index] = tensor(values, copy_shape(definition.shape), format)
    end
    optimizer:step_with_grads(continuation)
    restored:step_with_grads(continuation)
    for index, definition in ipairs(case.parameters) do
        check.tensor(restored_parameters[index], definition.shape,
            parameters[index]:to_table({ flat = true }), tolerance * 4)
    end

    if case.name == "warmup_beta1" then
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
        optimizer:step_with_grads(next_gradients)
        target:step_with_grads(next_gradients)
        for index, definition in ipairs(case.parameters) do
            check.tensor(target_parameters[index], definition.shape,
                parameters[index]:to_table({ flat = true }), tolerance * 4)
        end
    end
end

-- Option aliases, defaults, maximize, and validation.
local vector = tensor({ 1.2, -0.7, 0.4 }, { 3 }):requires_grad_()
local auto_hf = sm.optim.Adafactor({ vector }, { relative_step = true })
local auto_state = auto_hf:state_dict()
assert(auto_state.settings.compat == "huggingface" and auto_state.settings.lr == false)
assert(auto_state.settings.eps[1] == 1e-30 and auto_state.settings.eps[2] == 1e-3)
assert(auto_state.settings.beta1 == false and auto_state.settings.warmup_init == false)

local alias_options = { relative_step = false, scale_parameter = false, lr = 0.01,
    decay_rate = -0.7, clip_threshold = 1.5 }
local alias_a = sm.optim.Adafactor({ vector }, alias_options)
local alias_b = sm.optim.Adafactor({ vector }, { relative_step = false, scale_parameter = false,
    lr = 0.01, beta2_decay = -0.7, clip_threshold = 1.5 })
assert(alias_a:state_dict().settings.beta2_decay == -0.7)
assert(alias_a:state_dict().settings.clip_threshold == 1.5)
assert(alias_b:state_dict().settings.beta2_decay == -0.7)

local maximize_grads = { tensor({ 0.3, -0.01, 1.4 }, { 3 }) }
local normal_grads = { tensor({ -0.3, 0.01, -1.4 }, { 3 }) }
local max_param = tensor({ 1.2, -0.7, 0.4 }, { 3 }):requires_grad_()
local normal_param = tensor({ 1.2, -0.7, 0.4 }, { 3 }):requires_grad_()
local max_opt = sm.optim.Adafactor({ max_param }, { relative_step = true, maximize = true })
local normal_opt = sm.optim.Adafactor({ normal_param }, { relative_step = true })
max_opt:step_with_grads(maximize_grads)
normal_opt:step_with_grads(normal_grads)
check.tensor(max_param, { 3 }, normal_param:to_table({ flat = true }), 1e-6)

check.fails("Adafactor cannot combine manual lr and relative_step=true", function()
    sm.optim.Adafactor({ vector }, { relative_step = true, lr = 0.01 })
end)
check.fails("Adafactor lr must be a finite non-negative number", function()
    sm.optim.Adafactor({ vector }, { relative_step = false })
end)
check.fails("Adafactor warmup_init=true requires relative_step=true", function()
    sm.optim.Adafactor({ vector }, { relative_step = false, lr = 0.01, warmup_init = true })
end)
check.fails("Adafactor compat must be", function()
    sm.optim.Adafactor({ vector }, { compat = "other" })
end)
check.fails("HuggingFace Adafactor options require compat='huggingface'", function()
    sm.optim.Adafactor({ vector }, { compat = "pytorch", beta1 = 0.9 })
end)
check.fails("Adafactor decay_rate and beta2_decay cannot both be set", function()
    sm.optim.Adafactor({ vector }, { decay_rate = -0.8, beta2_decay = -0.8 })
end)
check.fails("Adafactor beta1 must be false or a finite number in [0, 1)", function()
    sm.optim.Adafactor({ vector }, { beta1 = 1 })
end)
check.fails("Adafactor beta1 must be false or a finite number in [0, 1)", function()
    sm.optim.Adafactor({ vector }, { beta1 = -0.1 })
end)
check.fails("Adafactor clip_threshold must be a finite positive number", function()
    sm.optim.Adafactor({ vector }, { clip_threshold = 0 })
end)
check.fails("Adafactor relative_step must be a boolean", function()
    sm.optim.Adafactor({ vector }, { relative_step = 1 })
end)
check.fails("Adafactor scale_parameter must be a boolean", function()
    sm.optim.Adafactor({ vector }, { scale_parameter = 1 })
end)
check.fails("Adafactor warmup_init must be a boolean", function()
    sm.optim.Adafactor({ vector }, { warmup_init = 1 })
end)
check.fails("Adafactor cannot combine manual lr and relative_step=true", function()
    local relative = sm.optim.Adafactor({ vector }, { relative_step = true })
    vector.grad = tensor({ 0.1, 0.2, 0.3 }, { 3 })
    relative:step(0.01)
end)

print("PASS " .. device .. " Adafactor HuggingFace options vs Transformers trajectories, moments, groups, checkpoint, and validation")
