-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local orthogonalize = require("snowmoon.backend.cpu.orthogonal")
local prng = require("snowmoon.core.prng")
local random = require("snowmoon.ops.random")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local init = {}
local fields = { seed = true, source = true, device = true, dtype = true, requires_grad = true, gain = true }
local fan_fields = { in_axis = true, out_axis = true, fan_in = true, fan_out = true }
local gains = { linear = 1, sigmoid = 1, tanh = 5 / 3, relu = math.sqrt(2), selu = 3 / 4 }

function init.calculate_gain(nonlinearity, negative_slope)
    if nonlinearity == "leaky_relu" then
        if negative_slope == nil then negative_slope = 0.01 end
        assert(type(negative_slope) == "number" and math.abs(negative_slope) < math.huge,
            "leaky_relu negative_slope must be finite")
        return math.sqrt(2 / (1 + negative_slope * negative_slope))
    end
    assert(negative_slope == nil, "negative_slope applies to leaky_relu")
    return assert(gains[nonlinearity], "unsupported nonlinearity for calculate_gain")
end

local function fans(shape, options)
    local output = layout.index(options.out_axis == nil and 1 or options.out_axis, #shape, "initializer out_axis")
    local input = layout.index(options.in_axis == nil and 2 or options.in_axis, #shape, "initializer in_axis")
    assert(input ~= output, "initializer in_axis and out_axis must be distinct")
    local receptive = 1
    for axis, extent in ipairs(shape) do
        if axis ~= input and axis ~= output then receptive = receptive * extent end
    end
    local function override(name, computed)
        local value = options[name]
        if value == nil then return computed end
        assert(type(value) == "number" and value > 0 and value < 2^53 and value % 1 == 0,
            name .. " must be a positive exact integer")
        return value
    end
    return override("fan_in", shape[input] * receptive), override("fan_out", shape[output] * receptive)
end

local function scale_for(shape, options, family, gain)
    local input, output = fans(shape, options)
    if family == "xavier" then
        return gain * math.sqrt(2 / math.max(1, input + output))
    end
    local mode = options.mode
    if mode == nil then mode = "fan_in" end
    assert(mode == "fan_in" or mode == "fan_out", "Kaiming mode must be 'fan_in' or 'fan_out'")
    return gain / math.sqrt(math.max(1, mode == "fan_in" and input or output))
end

local function source_for(options)
    if options.source ~= nil then
        assert(options.seed == nil, "initializer accepts either seed or source")
        assert(prng.is_key(options.source) or prng.is_generator(options.source),
            "initializer source must be a random key or generator")
        return options.source
    end
    local seed = options.seed
    if seed == nil then seed = math.random(0, 2^53 - 1) end
    return prng.key(seed)
end

local function orthogonal(shape, axis, count, source, target, gain)
    local packed_shape, inverse = { shape[axis] }, { [axis] = 1 }
    for dimension, extent in ipairs(shape) do
        if dimension ~= axis then
            packed_shape[#packed_shape + 1] = extent
            inverse[dimension] = #packed_shape
        end
    end
    local values = random.randn({ shape[axis], count / shape[axis] }, source)
    orthogonalize(tensor.state(values), gain)
    local result = values:reshape(packed_shape)
    if axis ~= 1 then result = result:permute(inverse) end
    if target ~= "cpu" or axis ~= 1 then result = result:to(target) end
    return result
end

local function prepare_options(name, family)
    local allowed = {}
    for field in pairs(fields) do allowed[field] = true end
    if family == "orthogonal" then
        allowed.row_axis = true
    else
        for field in pairs(fan_fields) do allowed[field] = true end
        if family == "kaiming" then allowed.mode = true end
    end
    return function(options)
        if options == nil then return {} end
        binding.options(options, allowed, name)
        return options
    end
end

local function define(name, family, uniform)
    local options_for = prepare_options(name, family)
    local function run(shape, options, target, format)
        local _, count = layout.contiguous(shape)
        assert(#shape >= 2, name .. " expects at least two dimensions")
        assert(format == "float32" or format == "bfloat16", name .. " requires float32 or bfloat16")
        local gain = options.gain
        if gain == nil then gain = family == "kaiming" and gains.relu or 1 end
        assert(type(gain) == "number" and gain >= 0 and dtype.scalar(gain) < math.huge,
            "initializer gain must be finite, non-negative, and representable in float32")
        local row_axis, scale
        if family == "orthogonal" then
            row_axis = layout.index(options.row_axis == nil and 1 or options.row_axis, #shape, "initializer row_axis")
        else
            scale = scale_for(shape, options, family, gain) * (uniform and math.sqrt(3) or 1)
            assert(dtype.scalar(scale) < math.huge, "initializer scale exceeds float32 range")
        end
        local source = source_for(options)
        if count == 0 then return tensor.empty(layout.copy(shape), target, format) end

        local result
        if row_axis then
            result = orthogonal(shape, row_axis, count, source, target, gain)
        elseif uniform then
            result = (random.rand(shape, source, { device = target }) * 2 - 1) * scale
        else
            result = random.randn(shape, source, { device = target }) * scale
        end
        if format == "bfloat16" then result = result:cast(format) end
        return result
    end

    init[name] = function(shape, options)
        capture.require_eager("weight initialization")
        replay.reject("weight initialization")
        layout.dense_length(shape, "initializer shape")
        options = options_for(options)
        local enabled = options.requires_grad
        assert(enabled == nil or type(enabled) == "boolean", "requires_grad must be a boolean")
        local target = device.normalize(options.device)
        local result = tape.no_grad(run, shape, options, target, dtype.resolve(options.dtype).name)
        if enabled then tape.require_grad(result, true) end
        return result
    end
    init[name .. "_"] = function(value, options)
        capture.require_eager("weight initialization")
        replay.reject("weight initialization")
        local state = assert(tensor.state(value), name .. "_ expects a tensor")
        options = options_for(options)
        assert(options.device == nil and options.dtype == nil and options.requires_grad == nil,
            "in-place initialization uses the tensor's device, dtype, and gradient setting")
        tensor.assert_writable(state)
        tape.assert_writes_allowed(value)
        return tape.no_grad(function()
            local result = run(state.shape, options, state.buffer.device, state.buffer.dtype)
            return registry.copy_into(value, result)
        end)
    end
end

define("xavier_uniform", "xavier", true)
define("xavier_normal", "xavier", false)
define("kaiming_uniform", "kaiming", true)
define("kaiming_normal", "kaiming", false)
define("orthogonal", "orthogonal")

return init
