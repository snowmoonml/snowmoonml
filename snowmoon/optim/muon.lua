-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local tensor = require("snowmoon.core.tensor")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.001, weight_decay = 0.1, momentum = 0.95, nesterov = true,
    ns_coefficients = { 3.4445, -4.7750, 2.0315 },
    eps = 1e-7, ns_steps = 5, adjust_lr_fn = "original",
}

local adjust_names = {
    original = true, match_rms_adamw = true, spectral_unclamped = true,
}

local function finite(value)
    return type(value) == "number" and value == value and math.abs(value) < math.huge
end

local function dense_coefficients(value)
    assert(type(value) == "table" and getmetatable(value) == nil,
        "Muon ns_coefficients must be a dense three-element array")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= 3 and key % 1 == 0,
            "Muon ns_coefficients must be a dense three-element array")
        count = count + 1
    end
    assert(count == 3 and #value == 3, "Muon ns_coefficients must be a dense three-element array")
    for index = 1, 3 do
        assert(finite(value[index]), "Muon ns_coefficients must contain finite numbers")
    end
    return { value[1], value[2], value[3] }
end

local function validate_settings(settings)
    assert(finite(settings.lr) and settings.lr >= 0, "Muon lr must be a finite non-negative number")
    assert(finite(settings.weight_decay) and settings.weight_decay >= 0,
        "Muon weight_decay must be a finite non-negative number")
    assert(finite(settings.momentum) and settings.momentum >= 0,
        "Muon momentum must be a finite non-negative number")
    assert(type(settings.nesterov) == "boolean", "Muon nesterov must be a boolean")
    assert(type(settings.adjust_lr_fn) == "string" and adjust_names[settings.adjust_lr_fn],
        "Muon adjust_lr_fn must be original, match_rms_adamw, or spectral_unclamped")
    assert(finite(settings.eps) and settings.eps > 0, "Muon eps must be a positive finite number")
    assert(type(settings.ns_steps) == "number" and settings.ns_steps == settings.ns_steps
        and settings.ns_steps % 1 == 0 and settings.ns_steps >= 1 and settings.ns_steps < 100,
        "Muon ns_steps must be an integer in [1, 99]")
    settings.ns_coefficients = dense_coefficients(settings.ns_coefficients)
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

local function copy_coefficients(left, right)
    assert(type(left) == "table" and type(right) == "table" and #left == 3 and #right == 3,
        "Muon ns_coefficients setting mismatch")
    for index = 1, 3 do
        assert(left[index] == right[index], "Muon setting mismatch: ns_coefficients")
    end
end

local function check(expected, actual, label)
    assert(type(actual) == "table", "missing " .. label .. " settings")
    for name, value in pairs(expected) do
        if name == "ns_coefficients" then
            copy_coefficients(value, actual[name])
        else
            assert(actual[name] == value, label .. " setting mismatch: " .. name)
        end
    end
    for name in pairs(actual) do
        assert(expected[name] ~= nil, "unknown " .. label .. " setting: " .. tostring(name))
    end
end

local codec = {
    parse = parse,
    copy = function(settings) return parse(settings) end,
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
                assert(#state.shape == 2, "Muon only supports 2D parameters; got rank " .. tostring(#state.shape))
            end
        end
    end
end

local function round_bf16(value)
    return value:cast("bfloat16"):cast("float32")
end

local function bf16_matmul(left, right)
    return left:cast("bfloat16"):matmul(right:cast("bfloat16"))
end

local function round_bf16_scalar(value, device)
    local probe = tensor.full({ 1 }, value, { device = device, dtype = "float32" })
    return probe:cast("bfloat16"):cast("float32"):get(1)
end

local function adjust_lr(settings, shape)
    local rows, columns = shape[1], shape[2]
    local ratio
    if settings.adjust_lr_fn == "original" then
        if columns == 0 then return settings.lr end
        ratio = math.sqrt(math.max(1, rows / columns))
    elseif settings.adjust_lr_fn == "match_rms_adamw" then
        ratio = 0.2 * math.sqrt(math.max(rows, columns))
    else
        if columns == 0 then return settings.lr end
        ratio = math.sqrt(rows / columns)
    end
    return settings.lr * ratio
end

local function orthogonalize(update, settings, device)
    local working = update:cast("bfloat16"):cast("float32")
    local shape = working:shape()
    local tall = shape[1] > shape[2]
    if tall then working = working:transpose(1, 2) end
    local squared = working * working
    local norm = round_bf16_scalar(squared:sum():sqrt():get(), device)
    if norm < settings.eps then norm = settings.eps end
    working = round_bf16(working / norm)
    local a, b, c = settings.ns_coefficients[1], settings.ns_coefficients[2],
        settings.ns_coefficients[3]
    for _ = 1, settings.ns_steps do
        local gram = round_bf16(bf16_matmul(working, working:transpose(1, 2)))
        local gram_product = bf16_matmul(gram, gram)
        local gram_update = round_bf16(gram * b + gram_product * c)
        local product = bf16_matmul(gram_update, working)
        working = round_bf16(working * a + product)
    end
    if tall then working = working:transpose(1, 2) end
    return working
end

local function update(parameter, gradient, state, settings)
    local parameter_state = tensor.state(parameter)
    local step = state and state.step + 1 or 1
    assert(step < 2^53, "optimizer step exceeds exact integer range")
    if parameter_state.count == 0 then
        return gradient * 0, { step = step, momentum_buffer = gradient * 0 }
    end
    local momentum = settings.momentum
    local buffer
    if state then
        buffer = state.momentum_buffer * momentum + gradient * (1 - momentum)
    else
        buffer = gradient * (1 - momentum)
    end
    local direction = settings.nesterov and (gradient * (1 - momentum) + buffer * momentum) or buffer
    local orthogonal = orthogonalize(direction, settings, parameter_state.buffer.device)
    orthogonal = orthogonal:cast(parameter_state.buffer.dtype)
    local lr = adjust_lr(settings, parameter_state.shape)
    local delta = parameter * (settings.lr * settings.weight_decay) + orthogonal * lr
    return delta, { step = step, momentum_buffer = buffer }
end

local function state_fields()
    return { momentum_buffer = true }
end

return function(parameters, options)
    validate_parameters(parameters)
    local settings = parse(defaults, options)
    return optimizer.new(parameters, "Muon", settings, update, nil, nil, state_fields, codec)
end
