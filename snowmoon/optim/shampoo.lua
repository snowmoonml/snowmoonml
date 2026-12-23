-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local linalg = require("snowmoon.ops.composites.linalg")
local tensor = require("snowmoon.core.tensor")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.01,
    beta1 = 0.9,
    beta2 = 1.0,
    beta3 = -1,
    epsilon = 1e-12,
    weight_decay = 0,
    weight_decay_type = "decoupled",
    max_preconditioner_dim = 1024,
    precondition_frequency = 1,
    start_preconditioning_step = -1,
    use_bias_correction = true,
    inverse_exponent = false,
    grafting = "none",
    grafting_epsilon = 1e-10,
    grafting_beta2 = 0.999,
}

local function finite(value)
    return type(value) == "number" and value == value and math.abs(value) < math.huge
end

local function positive_integer(value, name)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        "Shampoo " .. name .. " must be a positive integer")
    return value
end

local grafting_names = { none = true, sgd = true, adagrad = true, rmsprop = true, adam = true }
local decay_names = { l2 = true, decoupled = true }

local function validate_settings(settings)
    assert(finite(settings.lr) and settings.lr >= 0,
        "Shampoo lr must be a finite non-negative number")
    assert(finite(settings.beta1) and settings.beta1 >= 0 and settings.beta1 < 1,
        "Shampoo beta1 must be in [0, 1)")
    assert(finite(settings.beta2) and settings.beta2 >= 0 and settings.beta2 <= 1,
        "Shampoo beta2 must be in [0, 1]")
    if settings.beta3 ~= -1 then
        assert(finite(settings.beta3) and settings.beta3 >= 0 and settings.beta3 < 1,
            "Shampoo beta3 must be -1 or in [0, 1)")
    end
    assert(finite(settings.epsilon) and settings.epsilon > 0,
        "Shampoo epsilon must be a positive finite number")
    assert(finite(settings.weight_decay) and settings.weight_decay >= 0,
        "Shampoo weight_decay must be a finite non-negative number")
    if type(settings.weight_decay_type) == "string" then
        settings.weight_decay_type = settings.weight_decay_type:lower()
    end
    assert(type(settings.weight_decay_type) == "string" and decay_names[settings.weight_decay_type],
        "Shampoo weight_decay_type must be 'l2' or 'decoupled'")
    settings.max_preconditioner_dim = positive_integer(settings.max_preconditioner_dim,
        "max_preconditioner_dim")
    settings.precondition_frequency = positive_integer(settings.precondition_frequency,
        "precondition_frequency")
    if settings.start_preconditioning_step ~= -1 then
        settings.start_preconditioning_step = positive_integer(settings.start_preconditioning_step,
            "start_preconditioning_step")
        assert(settings.start_preconditioning_step >= settings.precondition_frequency,
            "Shampoo start_preconditioning_step must be -1 or at least precondition_frequency")
    end
    assert(type(settings.use_bias_correction) == "boolean",
        "Shampoo use_bias_correction must be a boolean")
    assert(settings.inverse_exponent == false
        or (finite(settings.inverse_exponent) and settings.inverse_exponent > 0),
        "Shampoo inverse_exponent must be false or a positive finite number")
    if type(settings.grafting) == "string" then settings.grafting = settings.grafting:lower() end
    assert(type(settings.grafting) == "string" and grafting_names[settings.grafting],
        "Shampoo grafting must be 'none', 'sgd', 'adagrad', 'rmsprop', or 'adam'")
    assert(finite(settings.grafting_epsilon) and settings.grafting_epsilon > 0,
        "Shampoo grafting_epsilon must be a positive finite number")
    assert(finite(settings.grafting_beta2) and settings.grafting_beta2 > 0 and settings.grafting_beta2 <= 1,
        "Shampoo grafting_beta2 must be in (0, 1]")
    return settings
end

local function parse(base, overrides)
    assert(type(base) == "table", "optimizer options must be a table")
    local settings = {}
    for key, value in pairs(base) do
        assert(defaults[key] ~= nil, "unknown optimizer option: " .. tostring(key))
        settings[key] = value
    end
    if overrides ~= nil then
        assert(type(overrides) == "table", "optimizer options must be a table")
        for key, value in pairs(overrides) do
            assert(defaults[key] ~= nil, "unknown optimizer option: " .. tostring(key))
            settings[key] = value
        end
    end
    return validate_settings(settings)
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

local codec = { parse = parse, copy = function(settings) return parse(settings) end, check = check }

local function axis_chunks(extent, limit)
    local chunks = {}
    local first = 1
    while first <= extent do
        local last = math.min(extent, first + limit - 1)
        chunks[#chunks + 1] = { first, last }
        first = last + 1
    end
    return chunks
end

local function block_layouts(shape, limit)
    if #shape == 0 then return { { shape = {}, ranges = {} } } end
    local results, ranges, dims = {}, {}, {}
    local function visit(axis)
        if axis > #shape then
            local block_shape, block_ranges = {}, {}
            for index = 1, #shape do
                block_shape[index] = dims[index]
                block_ranges[index] = { ranges[index][1], ranges[index][2] }
            end
            results[#results + 1] = { shape = block_shape, ranges = block_ranges }
            return
        end
        for _, chunk in ipairs(axis_chunks(shape[axis], limit)) do
            ranges[axis] = chunk
            dims[axis] = chunk[2] - chunk[1] + 1
            visit(axis + 1)
        end
    end
    visit(1)
    return results
end

local function factor_shapes_for(parameter, settings)
    local state = tensor.state(parameter)
    if state.count == 0 then return {} end
    local shapes = {}
    for _, block in ipairs(block_layouts(state.shape, settings.max_preconditioner_dim)) do
        for dimension = 1, #block.shape do
            local extent = block.shape[dimension]
            shapes[#shapes + 1] = { extent, extent }
        end
    end
    return shapes
end

local function state_fields(settings, parameter)
    local state = tensor.state(parameter)
    if state.count == 0 then return {} end
    local fields = {}
    local shapes = factor_shapes_for(parameter, settings)
    fields.factor_matrices = { tensors = true, shapes = shapes }
    fields.inv_factor_matrices = { tensors = true, shapes = shapes }
    if settings.beta1 > 0 then fields.filtered_grad = true end
    if settings.grafting == "adagrad" or settings.grafting == "rmsprop" or settings.grafting == "adam" then
        fields.graft_second_moment = true
    end
    return fields
end

local function slice_view(value, ranges)
    local view = value
    for axis = 1, #ranges do
        local range = ranges[axis]
        local extent = view:shape()[axis]
        if range[1] ~= 1 or range[2] ~= extent then
            view = view:slice(axis, range[1], range[2])
        end
    end
    return view
end

local function pop_row_axis(value)
    local shape = value:shape()
    if #shape == 1 then
        local next_shape = {}
        for index = 2, #shape do next_shape[index - 1] = shape[index] end
        next_shape[#shape] = shape[1]
        return next_shape
    end
    return shape
end

local function outer_factor(block, dimension)
    local shape = block:shape()
    local extent = shape[dimension]
    local rest = block:numel() / extent
    local ordered = block
    if #shape > 1 then
        local permutation = { dimension }
        for index = 1, #shape do
            if index ~= dimension then permutation[#permutation + 1] = index end
        end
        ordered = block:permute(permutation)
    end
    ordered = ordered:contiguous()
    local matrix = ordered:reshape({ extent, rest })
    return matrix:matmul(matrix:transpose(1, 2))
end

local function identity_matrix(extent, parameter)
    local state = tensor.state(parameter)
    local options = { device = state.buffer.device, dtype = state.buffer.dtype }
    if extent == 1 then return tensor.full({ 1, 1 }, 1, options) end
    return linalg.eye(extent, options)
end

local function matrix_inverse_root(matrix, root, epsilon)
    local extent = matrix:shape()[1]
    local state = tensor.state(matrix)
    local options = { device = state.buffer.device, dtype = state.buffer.dtype }
    if extent == 1 then
        local eigenvalue = math.max(matrix:get(1, 1) + epsilon, epsilon)
        return tensor.full({ 1, 1 }, eigenvalue ^ (-1 / root), options)
    end
    local identity = linalg.eye(extent, options)
    local shifted = matrix + epsilon * identity
    shifted = (shifted + shifted:transpose(1, 2)) * 0.5
    local values, vectors = linalg.eigh(shifted)
    local minimum = values:get(1)
    if minimum < epsilon then values = values + (epsilon - minimum) end
    local inverse = values:pow(-1 / root)
    return (vectors * inverse:reshape({ 1, extent })):matmul(vectors:transpose(1, 2))
end

local function ema_update(previous, target, beta)
    if previous == nil then return (1 - beta) * target end
    return previous + (1 - beta) * (target - previous)
end

local function precondition_block(block, shape, inverse_factors, first_factor)
    local current = block
    for dimension = 1, #shape do
        local factor = inverse_factors[first_factor + dimension - 1]
        local current_shape = current:shape()
        local leading = current_shape[1]
        if #current_shape == 1 then
            current = current:reshape({ 1, leading }):matmul(factor):reshape({ leading })
        else
            local rest = current:numel() / leading
            local matrix = current:reshape({ leading, rest })
            local output = matrix:transpose(1, 2):matmul(factor)
            local next_shape = {}
            for index = 2, #current_shape do next_shape[#next_shape + 1] = current_shape[index] end
            next_shape[#next_shape + 1] = leading
            current = output:contiguous():reshape(next_shape)
        end
    end
    return current
end

local function l2_norm(value)
    local state = tensor.state(value)
    if state.count == 0 then return 0 end
    local squared = (value * value):sum():get()
    return math.sqrt(math.max(squared, 0))
end

local function resolve_beta3(settings)
    if settings.beta3 == -1 then return settings.beta1 end
    return settings.beta3
end

local function update(parameter, gradient, state, settings)
    local parameter_state = tensor.state(parameter)
    local shape = parameter_state.shape
    local format = parameter_state.buffer.dtype
    local device = parameter_state.buffer.device
    local step = state and state.step + 1 or 1
    assert(step < 2^53, "optimizer step exceeds exact integer range")
    if parameter_state.count == 0 then
        return gradient * 0, { step = step }
    end

    local layouts = block_layouts(shape, settings.max_preconditioner_dim)
    local factor_shapes = factor_shapes_for(parameter, settings)
    local beta1, beta2 = settings.beta1, settings.beta2
    local beta3 = resolve_beta3(settings)
    local bias2 = 1
    if settings.use_bias_correction and beta2 < 1 then bias2 = 1 - beta2 ^ step end
    local weighting = beta2 == 1 and 1 or (1 - beta2)
    local start_step = settings.start_preconditioning_step == -1
        and settings.precondition_frequency or settings.start_preconditioning_step
    local perform_amortized = (step % settings.precondition_frequency == 0 and step > start_step)
        or step == start_step

    local working_gradient = gradient
    if settings.weight_decay_type == "l2" and settings.weight_decay ~= 0 then
        working_gradient = working_gradient + settings.weight_decay * parameter
    end

    local old_factors = state and state.factor_matrices or {}
    local old_inverse = state and state.inv_factor_matrices or {}
    local new_factors, new_inverse = {}, {}
    local blocks = {}
    local factor_index = 0
    local first_factors = {}

    for block_index, layout in ipairs(layouts) do
        local block_gradient = slice_view(working_gradient, layout.ranges):contiguous()
        blocks[block_index] = { layout = layout, gradient = block_gradient }
        first_factors[block_index] = factor_index + 1
        local order = #layout.shape
        local exponent = settings.inverse_exponent == false and (1 / (2 * math.max(order, 1)))
            or settings.inverse_exponent
        local root = 1 / exponent
        for dimension = 1, order do
            factor_index = factor_index + 1
            local extent = layout.shape[dimension]
            local outer = outer_factor(block_gradient, dimension)
            local previous = old_factors[factor_index]
            local factor
            if previous == nil then
                factor = weighting == 1 and outer or (weighting * outer)
            elseif beta2 == 1 then
                factor = previous + outer * weighting
            else
                factor = previous * beta2 + outer * weighting
            end
            new_factors[factor_index] = factor
            if perform_amortized then
                local corrected = bias2 == 1 and factor or factor / bias2
                new_inverse[factor_index] = matrix_inverse_root(corrected, root, settings.epsilon)
            elseif old_inverse[factor_index] ~= nil then
                new_inverse[factor_index] = old_inverse[factor_index]
            else
                new_inverse[factor_index] = identity_matrix(extent, parameter)
            end
        end
    end

    local next_state = { step = step, factor_matrices = new_factors, inv_factor_matrices = new_inverse }
    local filtered_gradient
    if beta1 > 0 then
        local previous = state and state.filtered_grad
        local updated, output
        if beta3 == beta1 then
            updated = ema_update(previous, working_gradient, beta1)
            output = updated
        else
            output = ema_update(previous, working_gradient, beta3)
            updated = ema_update(previous, working_gradient, beta1)
        end
        if settings.use_bias_correction then
            output = output / (1 - beta3 * beta1 ^ (step - 1))
        end
        filtered_gradient = output
        next_state.filtered_grad = updated
    else
        filtered_gradient = working_gradient
    end

    local graft_kind = settings.grafting
    local graft_moment, graft_bias = nil, 1
    if graft_kind == "adagrad" or graft_kind == "rmsprop" or graft_kind == "adam" then
        local beta = graft_kind == "adagrad" and 1 or settings.grafting_beta2
        local weight = beta == 1 and 1 or (1 - beta)
        local squared = working_gradient * working_gradient
        local previous = state and state.graft_second_moment
        if previous == nil then
            graft_moment = weight * squared
        elseif beta == 1 then
            graft_moment = previous + squared
        else
            graft_moment = previous * beta + squared * weight
        end
        if graft_kind == "adam" and settings.use_bias_correction and beta < 1 then
            graft_bias = 1 - beta ^ step
        end
        next_state.graft_second_moment = graft_moment
    end

    local use_grafting_only = graft_kind ~= "none" and step < start_step
    local search = tensor.full(shape, 0, { device = device, dtype = format })
    for block_index, block in ipairs(blocks) do
        local layout = block.layout
        local filtered_block = slice_view(filtered_gradient, layout.ranges):contiguous()
        local direction
        if use_grafting_only then
            if graft_kind == "sgd" then
                direction = filtered_block
            else
                local denominator = slice_view(graft_moment, layout.ranges):contiguous() / graft_bias
                denominator = denominator:sqrt() + settings.grafting_epsilon
                direction = filtered_block / denominator
            end
        else
            local shampoo_direction = precondition_block(filtered_block, layout.shape,
                new_inverse, first_factors[block_index])
            if graft_kind ~= "none" then
                local graft_direction
                if graft_kind == "sgd" then
                    graft_direction = filtered_block
                else
                    local denominator = slice_view(graft_moment, layout.ranges):contiguous() / graft_bias
                    denominator = denominator:sqrt() + settings.grafting_epsilon
                    graft_direction = filtered_block / denominator
                end
                local scale = l2_norm(graft_direction) / (l2_norm(shampoo_direction) + 1e-16)
                direction = shampoo_direction * scale
            else
                direction = shampoo_direction
            end
        end
        slice_view(search, layout.ranges):copy_(direction)
    end

    if settings.weight_decay_type == "decoupled" and settings.weight_decay ~= 0 then
        search = search + settings.weight_decay * parameter
    end
    return settings.lr * search, next_state
end

return function(parameters, options)
    local settings = parse(defaults, options)
    return optimizer.new(parameters, "Shampoo", settings, update, nil, nil, state_fields, codec)
end
