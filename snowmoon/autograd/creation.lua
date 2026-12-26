-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local random = require("snowmoon.ops.random")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function construct(constructor, first, second, options)
    if type(options) ~= "table" or options.requires_grad == nil then
        return constructor(first, second, options)
    end
    local enabled = options.requires_grad
    assert(type(enabled) == "boolean", "requires_grad must be a boolean")
    local tensor_options = {}
    for name, option in pairs(options) do
        if name ~= "requires_grad" then
            tensor_options[name] = option
        end
    end
    return tape.require_grad(constructor(first, second, tensor_options), enabled)
end

local function full(shape, value, options)
    return construct(tensor.full, shape, value, options)
end

local function like_options(value, options, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    options = options or {}
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad",
            "unknown tensor option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    return state, options
end

local function filled_like(value, fill, options, name)
    local state, opts = like_options(value, options, name)
    return construct(tensor.full, value:shape(), fill, {
        dtype = opts.dtype or state.buffer.dtype,
        device = opts.device or state.buffer.device,
        requires_grad = opts.requires_grad,
    })
end

local function zeros_like(value, options)
    return filled_like(value, 0, options, "zeros_like")
end

local function ones_like(value, options)
    return filled_like(value, 1, options, "ones_like")
end

local function full_like(value, fill, options)
    return filled_like(value, fill, options, "full_like")
end

local function sampled_like(value, source, options, normal, name)
    local state, opts = like_options(value, options, name)
    assert(source ~= nil, name .. " requires a random generator or key")
    local format = dtype.resolve(opts.dtype or state.buffer.dtype).name
    assert(dtype.is_floating(format), name .. " requires a floating-point dtype")
    local draw = normal and random.randn or random.rand
    local result = draw(value:shape(), source, {
        dtype = "float32",
        device = opts.device or state.buffer.device,
    })
    if format ~= "float32" then result = result:cast(format) end
    if opts.requires_grad then return tape.require_grad(result, true) end
    return result
end

local function rand_like(value, source, options)
    return sampled_like(value, source, options, false, "rand_like")
end

local function randn_like(value, source, options)
    return sampled_like(value, source, options, true, "randn_like")
end

local function arange(first, stop, step, options)
    if type(stop) == "table" and step == nil and options == nil then
        options, stop = stop, nil
    elseif type(step) == "table" and options == nil then
        options, step = step, nil
    end
    if stop == nil then first, stop = 0, first end
    if step == nil then step = 1 end
    options = options or {}
    assert(type(options) == "table", "arange options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad",
            "unknown arange option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    local format = options.dtype == nil and "int64" or dtype.resolve(options.dtype).name
    assert(format ~= "bool", "arange does not support boolean tensors")
    if options.requires_grad then
        assert(dtype.is_floating(format), "arange requires a floating-point dtype when requires_grad is true")
    end
    local result = tensor.arange(first, stop, step, { dtype = format, device = options.device })
    if options.requires_grad then return tape.require_grad(result, true) end
    return result
end

local function logspace(start, stop, steps, options)
    if type(steps) == "table" and options == nil then
        options, steps = steps, nil
    end
    if steps == nil then steps = 100 end
    assert(type(start) == "number" and start == start and math.abs(start) < math.huge,
        "logspace start must be a finite number")
    assert(type(stop) == "number" and stop == stop and math.abs(stop) < math.huge,
        "logspace stop must be a finite number")
    assert(type(steps) == "number" and steps >= 0 and steps < 2^53 and steps % 1 == 0,
        "logspace steps must be a non-negative integer")
    options = options or {}
    assert(type(options) == "table", "logspace options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad"
            or key == "base" or key == "endpoint",
            "unknown logspace option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    assert(options.endpoint == nil or type(options.endpoint) == "boolean",
        "logspace endpoint must be a boolean")
    local base = options.base == nil and 10 or options.base
    assert(type(base) == "number" and base == base and base > 0 and base < math.huge and base ~= 1,
        "logspace base must be positive and not 1")
    local format = dtype.resolve(options.dtype).name
    assert(dtype.is_floating(format), "logspace requires a floating-point dtype")
    local endpoint = options.endpoint ~= false
    local values = {}
    if steps == 1 then
        values[1] = base ^ start
    elseif steps > 1 then
        local denominator = endpoint and (steps - 1) or steps
        local span = stop - start
        for index = 1, steps do
            values[index] = base ^ (start + span * ((index - 1) / denominator))
        end
    end
    local result = tensor.new(values, { steps }, { dtype = format, device = options.device })
    if options.requires_grad then return tape.require_grad(result, true) end
    return result
end


local function geomspace(start, stop, steps, options)
    if type(steps) == "table" and options == nil then
        options, steps = steps, nil
    end
    if steps == nil then steps = 100 end
    assert(type(start) == "number" and start == start and math.abs(start) < math.huge,
        "geomspace start must be a finite number")
    assert(type(stop) == "number" and stop == stop and math.abs(stop) < math.huge,
        "geomspace stop must be a finite number")
    assert(start ~= 0 and stop ~= 0, "geomspace start and stop must be nonzero")
    assert((start < 0) == (stop < 0), "geomspace start and stop must have the same sign")
    assert(type(steps) == "number" and steps >= 0 and steps < 2^53 and steps % 1 == 0,
        "geomspace steps must be a non-negative integer")
    options = options or {}
    assert(type(options) == "table", "geomspace options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad" or key == "endpoint",
            "unknown geomspace option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    assert(options.endpoint == nil or type(options.endpoint) == "boolean",
        "geomspace endpoint must be a boolean")
    local format = dtype.resolve(options.dtype).name
    assert(dtype.is_floating(format), "geomspace requires a floating-point dtype")
    local endpoint = options.endpoint ~= false
    local values = {}
    if steps == 1 then
        values[1] = start
    elseif steps > 1 then
        local denominator = endpoint and (steps - 1) or steps
        local first_log, last_log = math.log(math.abs(start)), math.log(math.abs(stop))
        local negative = start < 0
        for index = 1, steps do
            local exponent = first_log + (last_log - first_log) * ((index - 1) / denominator)
            local value = math.exp(exponent)
            values[index] = negative and -value or value
        end
    end
    local result = tensor.new(values, { steps }, { dtype = format, device = options.device })
    if options.requires_grad then return tape.require_grad(result, true) end
    return result
end

local function linspace(start, stop, steps, options)
    if type(steps) == "table" and options == nil then
        options, steps = steps, nil
    end
    if steps == nil then steps = 100 end
    assert(type(start) == "number" and start == start and math.abs(start) < math.huge,
        "linspace start must be a finite number")
    assert(type(stop) == "number" and stop == stop and math.abs(stop) < math.huge,
        "linspace stop must be a finite number")
    assert(type(steps) == "number" and steps >= 0 and steps < 2^53 and steps % 1 == 0,
        "linspace steps must be a non-negative integer")
    options = options or {}
    assert(type(options) == "table", "linspace options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad",
            "unknown tensor option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    local format = dtype.resolve(options.dtype).name
    assert(dtype.is_floating(format), "linspace requires a floating-point dtype")
    local values = {}
    if steps == 1 then
        values[1] = start
    elseif steps > 1 then
        local span = stop - start
        for index = 1, steps do
            values[index] = start + span * ((index - 1) / (steps - 1))
        end
    end
    local result = tensor.new(values, { steps }, { dtype = format, device = options.device })
    if options.requires_grad then return tape.require_grad(result, true) end
    return result
end


return {
    arange = arange,
    construct = construct, full = full, like_options = like_options,
    filled_like = filled_like, zeros_like = zeros_like, ones_like = ones_like,
    full_like = full_like, sampled_like = sampled_like, rand_like = rand_like,
    randn_like = randn_like, logspace = logspace, linspace = linspace, geomspace = geomspace,
}
