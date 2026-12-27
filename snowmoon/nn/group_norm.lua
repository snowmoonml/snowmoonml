-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local normalize = require("snowmoon.ops.composites.group_norm")
local policy = require("snowmoon.autograd.remat_policy")
local registry = require("snowmoon.ops.registry")
local remat = require("snowmoon.autograd.remat")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local group_norm = {}
local functional_fields = { axis = true, epsilon = true, weight = true, bias = true, groups = true }
local module_fields = { axis = true, epsilon = true, weight = true, bias = true, groups = true,
    affine = true, device = true, dtype = true }

local function positive_integer(value)
    return type(value) == "number" and value > 0 and value < 2^53 and value % 1 == 0
end

local function options_for(options, fields, instance, name)
    if options == nil then options = {} end
    binding.options(options, fields, name)
    local groups = options.groups
    if instance then
        assert(groups == nil, name .. " uses one group per channel")
    else
        assert(positive_integer(groups), name .. " groups must be a positive integer")
    end
    local axis = options.axis
    assert(axis == nil or (positive_integer(axis) and axis > 1), name .. " axis must be a one-based non-batch axis")
    local epsilon = options.epsilon
    if epsilon == nil then epsilon = 1e-5 end
    assert(type(epsilon) == "number", name .. " epsilon must be positive and finite in float32")
    epsilon = dtype.scalar(epsilon)
    assert(epsilon > 0 and epsilon < math.huge, name .. " epsilon must be positive and finite in float32")
    return options, groups, axis, epsilon
end

local function run(input, channels, groups, axis, epsilon, weight, bias, name)
    local state = tensor.state(input)
    if state and state.buffer.device == "cuda" and state.count > 0
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active()
        and tape.recording() and tape.requires_grad(input) then
        local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
        if weight ~= nil then
            local weight_state = assert(tensor.state(weight))
            bytes = bytes + weight_state.count * dtype.resolve(weight_state.buffer.dtype).bytes
        end
        if bias ~= nil then
            local bias_state = assert(tensor.state(bias))
            bytes = bytes + bias_state.count * dtype.resolve(bias_state.buffer.dtype).bytes
        end
        if policy.select("group_norm", bytes) then
            if weight ~= nil and bias ~= nil then
                local wrapped = remat.wrap(function(input_value, weight_value, bias_value)
                    return normalize(input_value, channels, groups, axis, epsilon, weight_value, bias_value, name)
                end)
                return wrapped(input, weight, bias)
            elseif weight ~= nil then
                local wrapped = remat.wrap(function(input_value, weight_value)
                    return normalize(input_value, channels, groups, axis, epsilon, weight_value, nil, name)
                end)
                return wrapped(input, weight)
            elseif bias ~= nil then
                local wrapped = remat.wrap(function(input_value, bias_value)
                    return normalize(input_value, channels, groups, axis, epsilon, nil, bias_value, name)
                end)
                return wrapped(input, bias)
            end
            local wrapped = remat.wrap(function(input_value)
                return normalize(input_value, channels, groups, axis, epsilon, nil, nil, name)
            end)
            return wrapped(input)
        end
    end
    return normalize(input, channels, groups, axis, epsilon, weight, bias, name)
end

local function functional(instance, name)
    return function(input, options)
        local config, groups, axis, epsilon = options_for(options, functional_fields, instance, name)
        return run(input, nil, groups, axis, epsilon, config.weight, config.bias, name)
    end
end

local function forward(self, input)
    if self._expected_ranks ~= nil then
        local state = tensor.state(input)
        local rank = state and #state.shape or 0
        assert(self._expected_ranks[rank], self._rank_name .. " expects " .. self._rank_description)
    end
    return run(input, self._channels, self._groups, self._axis, self._epsilon, self.weight, self.bias, self._name)
end

local function parameter(value, shape, options, initial, name)
    if value ~= nil then return binding.tensor(value, shape, options.device, options.dtype, name) end
    return tape.require_grad(tensor.full(shape, initial, options), true)
end

local function constructor(instance, name)
    return function(channels, options)
        assert(positive_integer(channels), name .. " channels must be a positive integer")
        local config, groups, axis, epsilon = options_for(options, module_fields, instance, name)
        assert(groups == nil or channels % groups == 0, name .. " groups must divide the channel count")
        local affine = config.affine
        if affine == nil then affine = not instance end
        assert(type(affine) == "boolean", name .. " affine must be a boolean")
        assert(affine or (config.weight == nil and (config.bias == nil or config.bias == false)),
            name .. " supplied parameters require affine=true")

        local supplied = tensor.state(config.weight) or tensor.state(config.bias)
        local format = config.dtype
        if format == nil then format = supplied and supplied.buffer.dtype or "float32" end
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " dtype must be float32, float64, or bfloat16")
        local device = binding.device(config.device, config.weight, config.bias)

        local layer = Module(forward)
        layer._channels, layer._groups, layer._axis = channels, groups, axis
        layer._epsilon, layer._name = epsilon, name
        if affine then
            local shape, settings = { channels }, { device = device, dtype = format }
            layer:register_parameter("weight", parameter(config.weight, shape, settings, 1, name .. " weight"))
            if config.bias ~= false then
                local bias = config.bias
                if bias == true then bias = nil end
                layer:register_parameter("bias", parameter(bias, shape, settings, 0, name .. " bias"))
            end
        end
        return layer
    end
end

group_norm.GroupNorm = constructor(false, "GroupNorm")
group_norm.InstanceNorm = constructor(true, "InstanceNorm")
group_norm.group_norm = functional(false, "GroupNorm")
group_norm.instance_norm = functional(true, "InstanceNorm")

return group_norm
