-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cuda = require("snowmoon.backend.cuda.grad_scale")
local clip = require("snowmoon.optim.grad_clip")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local methods = {}
-- Keep both the scale and its reciprocal in the normal FP32 range.
local min_scale, max_scale = 2^-126, 2^126
local defaults = { initial_scale = 65536, growth_interval = 2000, growth_factor = 2, backoff_factor = 0.5 }

local function valid_scale(value)
    return type(value) == "number" and value >= min_scale and value <= max_scale
end

function methods:get_scale()
    return self._scale
end

function methods:scale(loss)
    capture.require_eager("scaling a loss")
    replay.reject("scaling a loss")
    local state = assert(tensor.state(loss), "GradScaler expects a loss tensor")
    assert(state.count == 1 and state.buffer.dtype == "float32", "GradScaler expects one float32 loss value")
    return loss * self._scale
end

local function unscale_values(gradients, reciprocal)
    local results, invalid = {}, nil
    local found_gradient, all_finite = false, true
    for index, value in ipairs(gradients) do
        local result = false
        if value ~= false then
            local state = assert(tensor.state(value), "expected a gradient tensor or false")
            assert(state.buffer.dtype == "float32", "GradScaler expects float32 gradients")
            found_gradient = true
            if state.buffer.device == "cuda" then
                invalid = invalid or cuda.flag()
                result = cuda.unscale(value, reciprocal, invalid)
            else
                result = value * reciprocal
                all_finite = result:isfinite():all():get() and all_finite
            end
        end
        results[index] = result
    end
    assert(found_gradient, "GradScaler requires at least one gradient")
    return results, all_finite and (not invalid or cuda.finite(invalid))
end

function methods:unscale(gradients)
    capture.require_eager("unscaling gradients")
    replay.reject("unscaling gradients")
    layout.dense_length(gradients, "GradScaler gradients", function(value)
        return value == false or tensor.state(value)
    end)
    local results, finite = tape.no_grad(unscale_values, gradients, 1 / self._scale)
    if finite then return results end
end

local function gradients_are_finite(gradients)
    local found = false
    for _, gradient in ipairs(gradients) do
        if gradient ~= false then
            found = true
            local state = assert(tensor.state(gradient), "GradScaler expects tensor gradients")
            assert(state.buffer.dtype == "float32", "GradScaler expects float32 gradients")
            if not gradient:isfinite():all():get() then return false end
        end
    end
    assert(found, "GradScaler requires at least one gradient")
    return true
end

local function collect_optimizer_gradients(optimizer, name)
    assert(type(optimizer) == "table" and type(optimizer.parameters) == "function",
        name .. " requires a Snowmoon optimizer")
    local gradients = {}
    for index, parameter in ipairs(optimizer:parameters()) do
        local grad = rawget(parameter, "grad")
        if grad ~= nil then
            local state = assert(tensor.state(grad), "GradScaler expects tensor gradients")
            local target = tensor.state(parameter)
            assert(state.buffer.device == target.buffer.device and state.buffer.dtype == target.buffer.dtype
                and layout.same_shape(state.shape, target.shape), "gradient must match its optimizer parameter")
        end
        gradients[index] = grad or false
    end
    return gradients
end

function methods:unscale_(optimizer)
    capture.require_eager("unscaling gradients")
    replay.reject("unscaling gradients")
    self._unscaled = self._unscaled or {}
    assert(self._unscaled[optimizer] == nil,
        "GradScaler unscale_ has already been called for this optimizer")
    local gradients = collect_optimizer_gradients(optimizer, "GradScaler unscale_")
    local results, finite = tape.no_grad(function()
        local values, ok = unscale_values(gradients, 1 / self._scale)
        for index, gradient in ipairs(gradients) do
            if gradient ~= false then gradient:copy_(values[index]) end
        end
        return values, ok
    end)
    self._unscaled[optimizer] = finite
    return finite
end

function methods:update(applied)
    capture.require_eager("updating the loss scale")
    replay.reject("updating the loss scale")
    assert(type(applied) == "boolean", "GradScaler update expects whether the optimizer step ran")
    self._unscaled = {}
    if not applied then
        self._scale = math.max(min_scale, self._scale * self._backoff_factor)
        self._growth_tracker = 0
    elseif self._growth_tracker + 1 == self._growth_interval then
        self._scale = math.min(max_scale, self._scale * self._growth_factor)
        self._growth_tracker = 0
    else
        self._growth_tracker = self._growth_tracker + 1
    end
end

local function step_options(options)
    assert(options == nil or type(options) == "table", "expected GradScaler step options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "lr" or key == "max_grad_norm" or key == "max_grad_value" or key == "norm_type",
            "unknown GradScaler step option: " .. tostring(key))
        if key ~= "norm_type" then
            assert(type(value) == "number" and value >= 0 and value < math.huge,
                key .. " must be finite and non-negative")
        end
    end
    local norm_type = options.norm_type
    if norm_type ~= nil then
        assert(type(norm_type) == "number" and norm_type == norm_type
            and (norm_type == math.huge or (norm_type > 0 and norm_type < math.huge)),
            "norm_type must be positive finite or math.huge")
        assert(options.max_grad_norm ~= nil, "GradScaler norm_type requires max_grad_norm")
    end
    return options
end

local function apply_step(self, optimizer, unscaled, options)
    if options.max_grad_norm ~= nil then
        unscaled = clip.clip_by_global_norm(unscaled, options.max_grad_norm, options.norm_type)
    end
    if options.max_grad_value ~= nil then
        unscaled = clip.clip_by_global_value(unscaled, options.max_grad_value)
    end
    if not tape.no_grad(gradients_are_finite, unscaled) then
        self:update(false)
        return false
    end
    optimizer:step_with_grads(unscaled, options.lr)
    self:update(true)
    return true
end

function methods:step(optimizer, options)
    capture.require_eager("applying a scaled optimizer step")
    replay.reject("applying a scaled optimizer step")
    assert(type(optimizer) == "table" and type(optimizer.parameters) == "function"
        and type(optimizer.step_with_grads) == "function", "GradScaler requires a Snowmoon optimizer")
    options = step_options(options)
    local gradients = collect_optimizer_gradients(optimizer, "GradScaler")
    local already = self._unscaled and self._unscaled[optimizer]
    local unscaled
    if already ~= nil then
        self._unscaled[optimizer] = nil
        if not already or not tape.no_grad(gradients_are_finite, gradients) then
            self:update(false)
            return false
        end
        unscaled = gradients
    else
        unscaled = self:unscale(gradients)
        if not unscaled then
            self:update(false)
            return false
        end
    end
    return apply_step(self, optimizer, unscaled, options)
end

function methods:step_with_grads(optimizer, gradients, options)
    capture.require_eager("applying a scaled optimizer step")
    replay.reject("applying a scaled optimizer step")
    assert(type(optimizer) == "table" and type(optimizer.parameters) == "function"
        and type(optimizer.step_with_grads) == "function", "GradScaler requires a Snowmoon optimizer")
    assert(self._unscaled == nil or self._unscaled[optimizer] == nil,
        "GradScaler step_with_grads cannot follow unscale_ for the same optimizer")
    layout.dense_length(gradients, "GradScaler gradients", function(value)
        return value == false or tensor.state(value)
    end)
    options = step_options(options)
    local parameters = optimizer:parameters()
    assert(#gradients == #parameters, "GradScaler gradients must match optimizer parameters")
    for index, parameter in ipairs(parameters) do
        local value = gradients[index]
        if value ~= false then
            local state = assert(tensor.state(value), "expected a gradient tensor or false")
            local target = assert(tensor.state(parameter), "GradScaler optimizer parameter must be a tensor")
            assert(state.buffer.dtype == "float32", "GradScaler expects float32 gradients")
            assert(state.buffer.device == target.buffer.device and state.buffer.dtype == target.buffer.dtype
                and layout.same_shape(state.shape, target.shape),
                "gradient must match its optimizer parameter")
        end
    end
    local unscaled = self:unscale(gradients)
    if not unscaled then
        self:update(false)
        return false
    end
    return apply_step(self, optimizer, unscaled, options)
end

function methods:state_dict()
    return { format = 1, scale = self._scale, growth_tracker = self._growth_tracker,
        growth_interval = self._growth_interval, growth_factor = self._growth_factor,
        backoff_factor = self._backoff_factor }
end

function methods:prepare_load_state_dict(state)
    capture.require_eager("restoring loss scaling state")
    replay.reject("restoring loss scaling state")
    assert(type(state) == "table" and state.format == 1, "unsupported GradScaler state format")
    assert(state.growth_interval == self._growth_interval and state.growth_factor == self._growth_factor
        and state.backoff_factor == self._backoff_factor, "GradScaler settings mismatch")
    local scale, tracker = state.scale, state.growth_tracker
    assert(valid_scale(scale) and type(tracker) == "number" and tracker >= 0
        and tracker < self._growth_interval and tracker % 1 == 0, "invalid GradScaler state")
    return function()
        self._scale, self._growth_tracker = scale, tracker
        self._unscaled = nil
    end
end

function methods:load_state_dict(state)
    self:prepare_load_state_dict(state)()
end

return function(options)
    assert(options == nil or type(options) == "table", "expected GradScaler options")
    local settings = {}
    for key, value in pairs(defaults) do settings[key] = value end
    for key, value in pairs(options or {}) do
        assert(defaults[key] ~= nil, "unknown GradScaler option: " .. tostring(key))
        settings[key] = value
    end
    assert(valid_scale(settings.initial_scale), "invalid GradScaler initial_scale")
    local interval, growth, backoff = settings.growth_interval, settings.growth_factor, settings.backoff_factor
    assert(type(interval) == "number" and interval >= 1 and interval < 2^53 and interval % 1 == 0,
        "GradScaler growth_interval must be a positive integer")
    assert(type(growth) == "number" and growth > 1 and growth < math.huge,
        "GradScaler growth_factor must be finite and greater than one")
    assert(type(backoff) == "number" and backoff > 0 and backoff < 1,
        "GradScaler backoff_factor must be between zero and one")
    return setmetatable({ _scale = settings.initial_scale, _growth_tracker = 0, _growth_interval = interval,
        _growth_factor = growth, _backoff_factor = backoff }, { __index = methods })
end
