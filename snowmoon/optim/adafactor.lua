-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local optimizer = require("snowmoon.optim.optimizer")

local defaults = {
    lr = 0.01, beta2_decay = -0.8, eps = { false, 1e-3 },
    d = 1, weight_decay = 0, maximize = false,
    relative_step = true, scale_parameter = true, warmup_init = false,
    beta1 = false, clip_threshold = 1, compat = "pytorch",
}
local hf_option_names = {
    relative_step = true, scale_parameter = true, warmup_init = true,
    beta1 = true, clip_threshold = true, decay_rate = true,
}

local function finite(value)
    return type(value) == "number" and value == value and math.abs(value) < math.huge
end

local function validate_eps(value)
    assert(type(value) == "table" and getmetatable(value) == nil,
        "Adafactor eps must be a dense two-element array {epsilon1, epsilon2}")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= 2 and key % 1 == 0,
            "Adafactor eps must be a dense two-element array {epsilon1, epsilon2}")
        count = count + 1
    end
    assert(count == 2, "Adafactor eps must be a dense two-element array {epsilon1, epsilon2}")
    local epsilon1, epsilon2 = value[1], value[2]
    assert(epsilon1 == false or (finite(epsilon1) and epsilon1 >= 0),
        "Adafactor eps1 must be false or a finite non-negative number")
    assert(finite(epsilon2) and epsilon2 >= 0, "Adafactor eps2 must be a finite non-negative number")
    return { epsilon1, epsilon2 }
end

local function validate_settings(settings)
    assert(settings.compat == "pytorch" or settings.compat == "huggingface",
        "Adafactor compat must be 'pytorch' or 'huggingface'")
    local hf = settings.compat == "huggingface"
    if hf then
        assert(type(settings.relative_step) == "boolean", "Adafactor relative_step must be a boolean")
        if settings.relative_step then
            assert(settings.lr == false, "Adafactor cannot combine manual lr and relative_step=true")
        else
            assert(finite(settings.lr) and settings.lr >= 0,
                "Adafactor lr must be a finite non-negative number")
        end
    else
        assert(finite(settings.lr) and settings.lr >= 0,
            "Adafactor lr must be a finite non-negative number")
    end
    assert(finite(settings.beta2_decay) and settings.beta2_decay <= 0,
        "Adafactor beta2_decay must be a finite non-positive number")
    validate_eps(settings.eps)
    assert(finite(settings.d) and settings.d >= 1, "Adafactor d must be a finite number >= 1")
    assert(finite(settings.weight_decay) and settings.weight_decay >= 0,
        "Adafactor weight_decay must be a finite non-negative number")
    assert(type(settings.maximize) == "boolean", "Adafactor maximize must be a boolean")
    assert(type(settings.relative_step) == "boolean", "Adafactor relative_step must be a boolean")
    assert(type(settings.scale_parameter) == "boolean", "Adafactor scale_parameter must be a boolean")
    assert(type(settings.warmup_init) == "boolean", "Adafactor warmup_init must be a boolean")
    assert(settings.beta1 == false or (finite(settings.beta1) and settings.beta1 >= 0 and settings.beta1 < 1),
        "Adafactor beta1 must be false or a finite number in [0, 1)")
    assert(finite(settings.clip_threshold) and settings.clip_threshold > 0,
        "Adafactor clip_threshold must be a finite positive number")
    if hf then
        assert(not settings.warmup_init or settings.relative_step,
            "Adafactor warmup_init=true requires relative_step=true")
    end
    return settings
end

local function parse(base, overrides)
    assert(type(base) == "table", "optimizer options must be a table")
    local is_defaults = base == defaults
    local previous_compat = not is_defaults and base.compat or nil
    local settings = {}
    for key, value in pairs(base) do
        assert(defaults[key] ~= nil, "unknown optimizer option: " .. tostring(key))
        if key == "eps" then
            settings.eps = validate_eps(value)
        else
            settings[key] = value
        end
    end
    local override_hf, override_compat = false, nil
    if overrides ~= nil then
        assert(type(overrides) == "table", "optimizer options must be a table")
        for key, value in pairs(overrides) do
            if key == "compat" then
                override_compat = value
            elseif key == "decay_rate" then
                assert(overrides.beta2_decay == nil, "Adafactor decay_rate and beta2_decay cannot both be set")
                settings.beta2_decay = value
                override_hf = true
            elseif key == "eps" then
                settings.eps = validate_eps(value)
            else
                assert(defaults[key] ~= nil, "unknown optimizer option: " .. tostring(key))
                if hf_option_names[key] then override_hf = true end
                settings[key] = value
            end
        end
    end
    if override_compat ~= nil then
        assert(override_compat == "pytorch" or override_compat == "huggingface",
            "Adafactor compat must be 'pytorch' or 'huggingface'")
        settings.compat = override_compat
    elseif is_defaults then
        settings.compat = override_hf and "huggingface" or "pytorch"
    elseif previous_compat == "pytorch" and override_hf then
        settings.compat = "huggingface"
    elseif previous_compat ~= nil then
        settings.compat = previous_compat
    end
    if settings.compat == "pytorch" and overrides ~= nil and override_hf then
        assert(false, "HuggingFace Adafactor options require compat='huggingface'")
    end
    local entered_hf = settings.compat == "huggingface" and previous_compat ~= "huggingface"
    if entered_hf then
        if is_defaults and (overrides == nil or overrides.eps == nil) then
            settings.eps = { 1e-30, 1e-3 }
        end
        if overrides == nil or overrides.lr == nil then
            if is_defaults or settings.relative_step then settings.lr = false end
        end
        if settings.compat == "huggingface" and overrides ~= nil
            and overrides.clip_threshold == nil and overrides.d ~= nil then
            settings.clip_threshold = overrides.d
        end
    elseif settings.compat == "huggingface" and overrides ~= nil
        and overrides.clip_threshold == nil and overrides.d ~= nil then
        settings.clip_threshold = overrides.d
    end
    return validate_settings(settings)
end

local function check(expected, actual, label)
    assert(type(actual) == "table", "missing " .. label .. " settings")
    for name, value in pairs(expected) do
        if name == "eps" then
            local got = actual.eps
            local ok = type(got) == "table" and getmetatable(got) == nil
                and got[1] == value[1] and got[2] == value[2]
            if ok then
                local count = 0
                for key in pairs(got) do
                    if key ~= 1 and key ~= 2 then ok = false end
                    count = count + 1
                end
                if count ~= 2 then ok = false end
            end
            assert(ok, label .. " setting mismatch: eps")
        else
            assert(actual[name] == value, label .. " setting mismatch: " .. name)
        end
    end
    for name in pairs(actual) do
        assert(expected[name] ~= nil, "unknown " .. label .. " setting: " .. tostring(name))
    end
end

local codec = { parse = parse, copy = function(settings) return parse(settings) end, check = check }

local function tensor_rms(value)
    local count = tensor.state(value).count
    if count == 0 then return 0 end
    local total = (value * value):sum():get()
    return math.sqrt(total / count)
end

local function epsilon1_for(parameter, settings)
    local configured = settings.eps[1]
    if configured ~= false then return configured end
    local format = tensor.state(parameter).buffer.dtype
    return format == "float64" and 2^-52 or 2^-23
end

local function lerp(previous, target, weight)
    if previous == nil then return target * weight end
    return previous + weight * (target - previous)
end

local function pytorch_update(parameter, gradient, state, settings)
    local shape = tensor.state(parameter).shape
    local rank = #shape
    local step = state and state.step + 1 or 1
    assert(step < 2^53, "optimizer step exceeds exact integer range")
    local direction = settings.maximize and -gradient or gradient
    local one_minus_beta2 = step ^ settings.beta2_decay
    local rho = math.min(settings.lr, 1 / math.sqrt(step))
    local alpha = math.max(settings.eps[2], tensor_rms(parameter)) * rho
    local epsilon1 = epsilon1_for(parameter, settings)
    local next_state = { step = step }
    local update_value
    if rank > 1 then
        local squared = direction * direction
        local row_mean = squared:sum(rank, true) / shape[rank]
        local col_mean = squared:sum(rank - 1, true) / shape[rank - 1]
        local row_var = lerp(state and state.row_var, row_mean, one_minus_beta2)
        local col_var = lerp(state and state.col_var, col_mean, one_minus_beta2)
        next_state.row_var, next_state.col_var = row_var, col_var
        local estimate = row_var:matmul(col_var)
        local denominator = row_var:mean(rank - 1, true):clamp(epsilon1)
        estimate = estimate / denominator
        update_value = estimate:clamp(epsilon1 * epsilon1):rsqrt() * direction
    else
        local squared = direction * direction
        local variance = lerp(state and state.variance, squared, one_minus_beta2)
        next_state.variance = variance
        update_value = variance:clamp(epsilon1 * epsilon1):rsqrt() * direction
    end
    local denominator = math.max(1, tensor_rms(update_value) / settings.d)
    local delta = (alpha / denominator) * update_value
    if settings.weight_decay ~= 0 then
        delta = delta + (settings.lr * settings.weight_decay) * parameter
    end
    return delta, next_state
end

local function huggingface_update(parameter, gradient, state, settings)
    local shape = tensor.state(parameter).shape
    local rank = #shape
    local step = state and state.step + 1 or 1
    assert(step < 2^53, "optimizer step exceeds exact integer range")
    local direction = settings.maximize and -gradient or gradient
    local new_weight = step ^ settings.beta2_decay
    local param_rms = tensor_rms(parameter)
    local relative
    if settings.relative_step then
        local min_step = settings.warmup_init and (1e-6 * step) or 1e-2
        relative = math.min(min_step, 1 / math.sqrt(step))
    else
        relative = settings.lr
    end
    local param_scale = 1
    if settings.scale_parameter then
        param_scale = math.max(settings.eps[2], param_rms)
    end
    local effective_lr = param_scale * relative
    local epsilon1 = epsilon1_for(parameter, settings)
    local update_base = direction * direction + epsilon1
    local next_state = { step = step }
    local update_value
    if rank > 1 then
        local row_mean = update_base:sum(rank, true) / shape[rank]
        local col_mean = update_base:sum(rank - 1, true) / shape[rank - 1]
        local row_var = lerp(state and state.row_var, row_mean, new_weight)
        local col_var = lerp(state and state.col_var, col_mean, new_weight)
        next_state.row_var, next_state.col_var = row_var, col_var
        local normalized_row = row_var / row_var:mean(rank - 1, true)
        local approximation = normalized_row:rsqrt() * col_var:rsqrt()
        update_value = approximation * direction
    else
        local variance = lerp(state and state.variance, update_base, new_weight)
        next_state.variance = variance
        update_value = variance:rsqrt() * direction
    end
    local denominator = math.max(1, tensor_rms(update_value) / settings.clip_threshold)
    update_value = (update_value / denominator) * effective_lr
    if settings.beta1 ~= false then
        local exp_avg = lerp(state and state.exp_avg, update_value, 1 - settings.beta1)
        next_state.exp_avg = exp_avg
        update_value = exp_avg
    end
    if settings.weight_decay ~= 0 then
        update_value = update_value + (effective_lr * settings.weight_decay) * parameter
    end
    return update_value, next_state
end

local function update(parameter, gradient, state, settings)
    if settings.compat == "huggingface" then
        return huggingface_update(parameter, gradient, state, settings)
    end
    return pytorch_update(parameter, gradient, state, settings)
end

local function row_factor_shape(parameter)
    local shape = layout.copy(tensor.state(parameter).shape)
    shape[#shape] = 1
    return shape
end

local function col_factor_shape(parameter)
    local shape = layout.copy(tensor.state(parameter).shape)
    shape[#shape - 1] = 1
    return shape
end

local function state_fields(settings, parameter)
    local fields = {}
    if #tensor.state(parameter).shape > 1 then
        fields.row_var = row_factor_shape
        fields.col_var = col_factor_shape
    else
        fields.variance = true
    end
    if settings.beta1 ~= false then fields.exp_avg = true end
    return fields
end

return function(parameters, options)
    local settings = parse(defaults, options)
    return optimizer.new(parameters, "Adafactor", settings, update, nil, nil, state_fields, codec)
end
