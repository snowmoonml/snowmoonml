-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.random")
local cuda = require("snowmoon.backend.cuda.random")
local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")
local reduction = require("snowmoon.ops.reduction")
local order = require("snowmoon.ops.primitives.order")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")
local ffi = require("ffi")

local function draw(shape, source, target, format, block_size, sampler, ...)
    assert(target ~= "metal" or sampler == "uniform" or sampler == "integers",
        sampler .. " sampling is unavailable on Metal")
    assert(target ~= "rocm", sampler .. " sampling is unavailable on ROCm")
    local _, count = layout.contiguous(shape)
    local low, high, position, stream, next_position = prng.reserve(source, math.ceil(count / block_size))
    local output = tensor.empty(shape, target, format)
    if count > 0 then
        local backend = target == "cuda" and cuda or cpu
        backend[sampler](tensor.state(output), low, high, position, ...)
    end
    if stream then stream.position = next_position end
    return output
end

local function capture_draw(name, shape, target, format, source, ...)
    local record, transform = capture.current()
    if not record then return end
    if transform ~= "sm.jit" then capture.require_eager("sampling random tensors") end
    assert(prng.is_key(source), name .. " inside sm.jit requires an immutable random key")
    local output = tensor.symbolic(shape, target, format)
    record(name, output, nil, ...)
    return output
end

local function shaped_options(shape, options)
    layout.dense_length(shape, "random shape")
    assert(options == nil or type(options) == "table", "random options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "device" or key == "dtype", "unknown random option: " .. tostring(key))
    end
    return layout.copy(shape), options
end

local function sample(shape, source, options, normal)
    shape, options = shaped_options(shape, options)
    assert(options.dtype == nil or options.dtype == "float32", "random sampling currently requires float32")
    local target = device.normalize(options.device)
    local result = capture_draw("random_sample", shape, target, "float32", source, shape, source, target, normal)
    return result or draw(shape, source, target, "float32", 4, "uniform", normal)
end

local function rand(shape, source, options)
    return sample(shape, source, options, false)
end

local function randn(shape, source, options)
    return sample(shape, source, options, true)
end

local function index_dtype(value)
    if value == nil then return "int64" end
    assert(value == "int32" or value == "int64", "integer sampling dtype must be int32 or int64")
    return value
end

local function randint(first, stop, shape, source, options)
    shape, options = shaped_options(shape, options)
    local format = index_dtype(options.dtype)
    local encode = dtype.resolve("int64").encode
    first, stop = encode(first), encode(stop)
    assert(first < stop, "randint requires low < high")
    if format == "int32" then
        assert(first >= -2147483648LL and stop <= 2147483648LL, "randint bounds exceed int32")
    end
    local start = ffi.cast("uint64_t", first)
    local span = ffi.cast("uint64_t", stop) - start
    local target = device.normalize(options.device)
    local result = capture_draw("random_integers", shape, target, format, source, shape, source, target, format, start, span)
    return result or draw(shape, source, target, format, 1, "integers", start, span)
end

local function floating_input(value, name)
    local input = tensor.state(value)
    assert(input and (input.buffer.dtype == "float32" or input.buffer.dtype == "bfloat16"),
        name .. " expects a float32 or bfloat16 tensor")
    local check = replay.current()
    if check then check(value) end
    return input
end

local function bernoulli(probabilities, source)
    local input = floating_input(probabilities, "bernoulli")
    local target = input.buffer.device
    local result = capture_draw("random_bernoulli", input.shape, target, "bool", source, probabilities, source)
    return result or draw(layout.copy(input.shape), source, target, "bool", 1, "bernoulli", input)
end

local function categorical(weights, source, options)
    local input = floating_input(weights, "categorical")
    if options == nil then options = {} end
    assert(type(options) == "table", "categorical options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "samples" or key == "dtype", "unknown categorical option: " .. tostring(key))
    end
    local axis = options.axis == nil and #input.shape or options.axis
    layout.index(axis, #input.shape, "categorical class axis")
    local plan = reduction(input, axis)
    assert(plan.reduction_count > 0, "categorical requires a non-empty class axis")
    local format = index_dtype(options.dtype)
    assert(format ~= "int32" or plan.reduction_count < 2^31, "categorical index may exceed int32; use int64")
    local count, shape = options.samples, layout.copy(plan.shape)
    if count ~= nil then
        assert(type(count) == "number" and count >= 0 and count < 2^53 and count % 1 == 0,
            "categorical samples must be a non-negative integer")
        shape[#shape + 1] = count
    end
    local target = input.buffer.device
    local captured = capture_draw("random_categorical", shape, target, format, source, weights, source, axis, count, format)
    if captured then return captured end
    local result = draw(shape, source, target, format, 1, "categorical", input, plan, count or 1)
    local output = tensor.state(result)
    if output.count > 0 then storage.record_index_bounds(output.buffer, 1, plan.reduction_count) end
    return result
end

registry.register_extension("random_fold_in", prng.fold_in)
registry.register_extension("random_sample", function(shape, source, target, normal)
    return draw(shape, source, target, "float32", 4, "uniform", normal)
end)
registry.register_extension("random_integers", function(shape, source, target, format, start, span)
    return draw(shape, source, target, format, 1, "integers", start, span)
end)
registry.register_extension("random_bernoulli", bernoulli)
registry.register_extension("random_categorical", function(weights, key, axis, samples, format)
    return categorical(weights, key, { axis = axis, samples = samples, dtype = format })
end)

local function randperm(n, source, options)
    assert(type(n) == "number" and n >= 0 and n < 2^53 and n % 1 == 0,
        "randperm n must be a non-negative exact integer")
    assert(source ~= nil, "randperm requires a random generator or key")
    if options == nil then options = {} end
    assert(type(options) == "table", "randperm options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device", "unknown randperm option: " .. tostring(key))
    end
    local format = index_dtype(options.dtype)
    local target = device.normalize(options.device)
    if n == 0 then
        return tensor.full({ 0 }, 0, { device = target, dtype = format })
    end
    local keys = draw({ n }, source, target, "float32", 4, "uniform", false)
    return order.argsort(keys, 1, { dtype = format })
end

return { rand = rand, randn = randn, randint = randint, bernoulli = bernoulli, categorical = categorical,
    randperm = randperm,
    key = prng.key, generator = prng.generator, fold_in = prng.fold_in }
