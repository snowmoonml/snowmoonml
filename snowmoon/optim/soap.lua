-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- SOAP optimizer (Adam in the eigenbasis of Shampoo preconditioners) following
-- the authors' reference implementation (nikhilvyas/SOAP, soap.py) for 1D/2D
-- parameters: first call initializes GG/Q and skips the parameter update;
-- subsequent calls run Adam moments in the current eigenbasis, update the
-- preconditions with moving-average outer products, periodically refresh Q via
-- power iteration + QR, and apply decoupled weight decay.

local indexed = require("snowmoon.ops.primitives.indexed")
local linalg = require("snowmoon.ops.composites.linalg")
local order = require("snowmoon.ops.primitives.order")
local tensor = require("snowmoon.core.tensor")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.003,
    beta1 = 0.95,
    beta2 = 0.95,
    shampoo_beta = -1,
    eps = 1e-8,
    weight_decay = 0.01,
    precondition_frequency = 10,
    max_precond_dim = 10000,
    merge_dims = false,
    precondition_1d = false,
    normalize_grads = false,
    correct_bias = true,
}

local function finite(value)
    return type(value) == "number" and value == value and math.abs(value) < math.huge
end

local function positive_integer(value, name)
    assert(type(value) == "number" and value == value and value >= 1 and value < 2^53
        and value % 1 == 0, "SOAP " .. name .. " must be a positive integer")
    return value
end

local function check_betas(value, name)
    assert(type(value) == "table" and getmetatable(value) == nil,
        "SOAP " .. name .. " must be a dense two-element array")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= 2 and key % 1 == 0,
            "SOAP " .. name .. " must be a dense two-element array")
        count = count + 1
    end
    assert(count == 2 and #value == 2, "SOAP " .. name .. " must be a dense two-element array")
    for index = 1, 2 do
        assert(finite(value[index]) and value[index] >= 0 and value[index] < 1,
            "SOAP betas must be in [0, 1)")
    end
    return value[1], value[2]
end

local function validate(settings)
    assert(finite(settings.lr) and settings.lr >= 0,
        "SOAP lr must be a finite non-negative number")
    for _, name in ipairs({ "beta1", "beta2" }) do
        assert(finite(settings[name]) and settings[name] >= 0 and settings[name] < 1,
            "SOAP " .. name .. " must be in [0, 1)")
    end
    assert(settings.shampoo_beta == -1
        or (finite(settings.shampoo_beta) and settings.shampoo_beta >= 0 and settings.shampoo_beta < 1),
        "SOAP shampoo_beta must be -1 or in [0, 1)")
    assert(finite(settings.eps) and settings.eps > 0,
        "SOAP eps must be a positive finite number")
    assert(finite(settings.weight_decay) and settings.weight_decay >= 0,
        "SOAP weight_decay must be a finite non-negative number")
    positive_integer(settings.precondition_frequency, "precondition_frequency")
    positive_integer(settings.max_precond_dim, "max_precond_dim")
    assert(type(settings.precondition_1d) == "boolean",
        "SOAP precondition_1d must be a boolean")
    assert(type(settings.normalize_grads) == "boolean",
        "SOAP normalize_grads must be a boolean")
    assert(type(settings.correct_bias) == "boolean",
        "SOAP correct_bias must be a boolean")
    assert(type(settings.merge_dims) == "boolean", "SOAP merge_dims must be a boolean")
    assert(settings.merge_dims == false,
        "SOAP merge_dims=true is not supported; only 1D/2D parameters are supported")
    return settings
end

local function normalize_options(input, base)
    assert(type(input) == "table", "optimizer options must be a table")
    local overrides = {}
    local betas
    for key, value in pairs(input) do
        if key == "betas" then
            betas = value
        else
            assert(defaults[key] ~= nil, "unknown optimizer option: " .. tostring(key))
            overrides[key] = value
        end
    end
    if betas ~= nil then
        assert(input.beta1 == nil and input.beta2 == nil,
            "SOAP betas cannot be combined with beta1 or beta2")
        local beta1, beta2 = check_betas(betas, "betas")
        overrides.beta1, overrides.beta2 = beta1, beta2
    end
    local settings = {}
    for key, value in pairs(base) do settings[key] = value end
    for key, value in pairs(overrides) do settings[key] = value end
    return settings
end

local function parse(base, overrides)
    local settings = normalize_options(base, base)
    if overrides ~= nil then settings = normalize_options(overrides, settings) end
    return validate(settings)
end

local function check(expected, actual, label)
    assert(type(actual) == "table", "missing " .. label .. " settings")
    for name, value in pairs(expected) do
        assert(actual[name] == value, label .. " setting mismatch: " .. name)
    end
    for name in pairs(actual) do
        assert(expected[name] ~= nil, "unknown " .. label .. " setting: " .. tostring(name))
    end
end

local codec = {
    parse = parse,
    copy = function(settings)
        local copy = {}
        for key, value in pairs(settings) do copy[key] = value end
        return validate(copy)
    end,
    check = check,
}

local function validate_parameters(parameters)
    local grouped = type(parameters[1]) == "table" and not tensor.state(parameters[1])
    local specifications = grouped and parameters or { { params = parameters } }
    for _, specification in ipairs(specifications) do
        assert(type(specification) == "table" and type(specification.params) == "table",
            "optimizer groups require a params array")
        for _, parameter in ipairs(specification.params) do
            local state = tensor.state(parameter)
            if state then
                assert(#state.shape == 1 or #state.shape == 2,
                    "SOAP only supports 1D and 2D parameters; got rank " .. tostring(#state.shape))
            end
        end
    end
end

local function active_axes(shape, settings)
    local axes = {}
    if #shape == 1 then
        if settings.precondition_1d and shape[1] <= settings.max_precond_dim then axes[1] = 1 end
    elseif #shape == 2 then
        if shape[1] <= settings.max_precond_dim then axes[#axes + 1] = 1 end
        if shape[2] <= settings.max_precond_dim then axes[#axes + 1] = 2 end
    end
    return axes
end

local function factor_shapes(settings, parameter)
    local state = tensor.state(parameter)
    if state == nil or state.count == 0 then return {} end
    local axes = active_axes(state.shape, settings)
    local shapes = {}
    for index, axis in ipairs(axes) do
        local dim = state.shape[axis]
        shapes[index] = { dim, dim }
    end
    return shapes
end

local function state_fields(settings, parameter)
    local fields = { exp_avg = true, exp_avg_sq = true }
    local shapes = factor_shapes(settings, parameter)
    if #shapes > 0 then
        fields.gg = { tensors = true, shapes = shapes }
        fields.q = { tensors = true, shapes = shapes }
    end
    return fields
end

local function reverse_columns(matrix)
    local shape = matrix:shape()
    local rows, columns = shape[1], shape[2]
    local ids = {}
    for index = 1, columns do ids[index] = columns - index + 1 end
    local indices = tensor.new_indices(ids, { 1, columns },
        { dtype = "int64", device = matrix:device() }):expand({ rows, columns })
    return indexed.gather(matrix, 2, indices)
end

local function reorder_axis(value, axis, ids)
    local shape = value:shape()
    local count = ids:shape()[1]
    if #shape == 1 then
        return indexed.gather(value, 1, ids)
    end
    local indices
    if axis == 1 then
        indices = ids:reshape({ count, 1 }):expand({ count, shape[2] })
    else
        indices = ids:reshape({ 1, count }):expand({ shape[1], count })
    end
    return indexed.gather(value, axis, indices)
end

local function orthogonal_matrix(matrix)
    local dim = matrix:shape()[1]
    local eye = linalg.eye(dim, { device = matrix:device(), dtype = matrix:dtype() })
    local _, vectors = linalg.eigh(matrix + eye * 1e-30)
    return reverse_columns(vectors)
end

local function orthogonal_matrices(factors)
    local result = {}
    for index = 1, #factors do result[index] = orthogonal_matrix(factors[index]) end
    return result
end

local function q_by_axis(axes, q_list)
    local result = {}
    for index, axis in ipairs(axes) do result[axis] = q_list[index] end
    return result
end

local function factor_product(gradient, shape, axis)
    if #shape == 1 then
        local column = gradient:reshape({ shape[1], 1 })
        return column:matmul(column:transpose(1, 2))
    elseif axis == 1 then
        return gradient:matmul(gradient:transpose(1, 2))
    end
    return gradient:transpose(1, 2):matmul(gradient)
end

local function project_forward(value, shape, q)
    if #shape == 1 then
        local matrix = q[1]
        if matrix == nil then return value end
        return matrix:transpose(1, 2):matmul(value:reshape({ shape[1], 1 })):reshape({ shape[1] })
    end
    local result = value
    if q[1] ~= nil then result = q[1]:transpose(1, 2):matmul(result) end
    if q[2] ~= nil then result = result:matmul(q[2]) end
    return result
end

local function project_back(value, shape, q)
    if #shape == 1 then
        local matrix = q[1]
        if matrix == nil then return value end
        return matrix:matmul(value:reshape({ shape[1], 1 })):reshape({ shape[1] })
    end
    local result = value
    if q[1] ~= nil then result = q[1]:matmul(result) end
    if q[2] ~= nil then result = result:matmul(q[2]:transpose(1, 2)) end
    return result
end

local function update_factors(gg, gradient, axes, shape, shampoo_beta)
    local weight = 1 - shampoo_beta
    local result = {}
    for index, axis in ipairs(axes) do
        local outer = factor_product(gradient, shape, axis)
        result[index] = gg[index] * shampoo_beta + outer * weight
    end
    return result
end

local function update_qr(gg, q, exp_avg_sq, axes, parameter)
    local new_q = {}
    local reordered = exp_avg_sq
    for index, axis in ipairs(axes) do
        local matrix, orthogonal = gg[index], q[index]
        local product = matrix:matmul(orthogonal)
        local estimates = (orthogonal * product):sum(1, false)
        local ids = order.argsort(estimates, 1, { descending = true, dtype = "int64" })
        reordered = reorder_axis(reordered, axis, ids)
        local dim = orthogonal:shape()[2]
        local indices = ids:reshape({ 1, dim }):expand({ dim, dim })
        local sorted = indexed.gather(orthogonal, 2, indices)
        local power = matrix:matmul(sorted)
        new_q[index] = linalg.qr(power)
    end
    return new_q, reordered
end

local function update(parameter, gradient, state, settings)
    local parameter_state = tensor.state(parameter)
    local shape = parameter_state.shape
    local axes = active_axes(shape, settings)
    local beta1, beta2 = settings.beta1, settings.beta2
    local shampoo_beta = settings.shampoo_beta >= 0 and settings.shampoo_beta or beta2

    if parameter_state.count == 0 then
        if state == nil then
            return gradient * 0, { step = 1, exp_avg = gradient * 0, exp_avg_sq = gradient * 0 }
        end
        return gradient * 0, { step = state.step + 1, exp_avg = state.exp_avg * 0,
            exp_avg_sq = state.exp_avg_sq * 0 }
    end

    if state == nil then
        local exp_avg = gradient * 0
        local exp_avg_sq = gradient * 0
        if #axes == 0 then
            return gradient * 0, { step = 1, exp_avg = exp_avg, exp_avg_sq = exp_avg_sq }
        end
        local gg = {}
        for index, axis in ipairs(axes) do
            gg[index] = factor_product(gradient, shape, axis) * (1 - shampoo_beta)
        end
        local q = orthogonal_matrices(gg)
        return gradient * 0, { step = 1, exp_avg = exp_avg, exp_avg_sq = exp_avg_sq,
            gg = gg, q = q }
    end

    local official_step = state.step
    local q_map = {}
    if #axes > 0 then q_map = q_by_axis(axes, state.q) end
    local grad_projected = project_forward(gradient, shape, q_map)
    local exp_avg = state.exp_avg * beta1 + grad_projected * (1 - beta1)
    local exp_avg_sq = state.exp_avg_sq * beta2 + (grad_projected * grad_projected) * (1 - beta2)
    local denominator = exp_avg_sq:sqrt() + settings.eps
    local norm_grad = project_back(exp_avg / denominator, shape, q_map)
    if settings.normalize_grads then
        local rms = (norm_grad * norm_grad):mean():sqrt()
        norm_grad = norm_grad / (rms + 1e-30)
    end
    local step_size = settings.lr
    if settings.correct_bias then
        local bias1 = 1 - beta1 ^ official_step
        local bias2 = 1 - beta2 ^ official_step
        step_size = step_size * math.sqrt(bias2) / bias1
    end
    local updated = parameter - norm_grad * step_size
    if settings.weight_decay > 0 then
        updated = updated * (1 - settings.lr * settings.weight_decay)
    end
    local delta = parameter - updated

    if #axes == 0 then
        return delta, { step = official_step + 1, exp_avg = exp_avg, exp_avg_sq = exp_avg_sq }
    end

    local exp_avg_original = project_back(exp_avg, shape, q_map)
    local new_gg = update_factors(state.gg, gradient, axes, shape, shampoo_beta)
    local new_q, new_exp_avg_sq = state.q, exp_avg_sq
    if official_step % settings.precondition_frequency == 0 then
        new_q, new_exp_avg_sq = update_qr(new_gg, state.q, new_exp_avg_sq, axes)
    end
    local final_exp_avg = project_forward(exp_avg_original, shape, q_by_axis(axes, new_q))
    return delta, { step = official_step + 1, exp_avg = final_exp_avg,
        exp_avg_sq = new_exp_avg_sq, gg = new_gg, q = new_q }
end

return function(parameters, options)
    validate_parameters(parameters)
    local settings = parse(defaults, options)
    return optimizer.new(parameters, "SOAP", settings, update, nil, nil, state_fields, codec)
end
