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

local function unscale(gradients, reciprocal)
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
    if all_finite and (not invalid or cuda.finite(invalid)) then return results end
end

function methods:unscale(gradients)
    capture.require_eager("unscaling gradients")
    replay.reject("unscaling gradients")
    layout.dense_length(gradients, "GradScaler gradients", function(value)
        return value == false or tensor.state(value)
    end)
    return tape.no_grad(unscale, gradients, 1 / self._scale)
end

function methods:update(applied)
    capture.require_eager("updating the loss scale")
    replay.reject("updating the loss scale")
    assert(type(applied) == "boolean", "GradScaler update expects whether the optimizer step ran")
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

function methods:step(optimizer, options)
    capture.require_eager("applying a scaled optimizer step")
    replay.reject("applying a scaled optimizer step")
    assert(type(optimizer) == "table" and type(optimizer.parameters) == "function"
        and type(optimizer.step_with_grads) == "function", "GradScaler requires a Snowmoon optimizer")
    assert(options == nil or type(options) == "table", "expected GradScaler step options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "lr" or key == "max_grad_norm", "unknown GradScaler step option: " .. tostring(key))
        assert(type(value) == "number" and value >= 0 and value < math.huge, key .. " must be finite and non-negative")
    end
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
    local unscaled = self:unscale(gradients)
    if not unscaled then
        self:update(false)
        return false
    end
    if options.max_grad_norm ~= nil then
        unscaled = clip.clip_by_global_norm(unscaled, options.max_grad_norm)
    end
    optimizer:step_with_grads(unscaled, options.lr)
    self:update(true)
    return true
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
    return function() self._scale, self._growth_tracker = scale, tracker end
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
