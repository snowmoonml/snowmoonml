-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dropout = require("snowmoon.ops.composites.dropout")
local prng = require("snowmoon.core.prng")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local alpha = 1.7580993408473766
local fields = { seed = true, generator = true }

local function validate_probability(probability, name)
    assert(type(probability) == "number" and probability >= 0 and probability < 1,
        name .. " probability must be in [0, 1)")
end

local function validate_source(source, name)
    assert(source ~= nil, name .. " requires a random generator, key, or seed")
end

local function apply_alpha(input, probability, source, mask_shape, name)
    local state = assert(tensor.state(input), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " expects a float32, float64, or bfloat16 tensor")
    if probability == 0 or state.count == 0 then return input end
    validate_source(source, name)
    local wide = format == "bfloat16" and input:cast("float32") or input
    local ones = tensor.full(mask_shape or state.shape, 1,
        { device = state.buffer.device, dtype = "float32" })
    local scaled = dropout(ones, probability, source)
    local mask = scaled * (1 - probability)
    if format == "float64" then mask = mask:cast("float64") end
    local a = 1 / math.sqrt((alpha * alpha * probability + 1) * (1 - probability))
    local alpha_a = alpha * a
    local result = wide * (mask * a) + ((mask - 1) * alpha_a + alpha_a * probability)
    if format == "bfloat16" then result = result:cast("bfloat16") end
    return result
end

local function alpha_forward(self, input, source)
    local state = assert(tensor.state(input), "AlphaDropout expects a tensor")
    if self:training_mode() == false or self.probability == 0 or state.count == 0 then return input end
    if source ~= nil then
        assert(prng.is_key(source) or prng.is_generator(source),
            "AlphaDropout expects a random generator or key")
    end
    return apply_alpha(input, self.probability, source or self.generator, nil, "AlphaDropout")
end

local function feature_forward(self, input, source)
    local state = assert(tensor.state(input), "FeatureAlphaDropout expects a tensor")
    assert(#state.shape >= 2, "FeatureAlphaDropout expects at least two dimensions")
    if self:training_mode() == false or self.probability == 0 or state.count == 0 then return input end
    if source ~= nil then
        assert(prng.is_key(source) or prng.is_generator(source),
            "FeatureAlphaDropout expects a random generator or key")
    end
    local mask_shape = {}
    for axis = 1, #state.shape do
        mask_shape[axis] = (axis == 1 or axis == #state.shape) and state.shape[axis] or 1
    end
    return apply_alpha(input, self.probability, source or self.generator, mask_shape, "FeatureAlphaDropout")
end

local function constructor(name, run)
    return function(probability, options)
        capture.require_eager("creating a " .. name .. " module")
        replay.reject("creating a " .. name .. " module")
        if probability == nil then probability = 0.5 end
        validate_probability(probability, name)
        if options == nil then options = {} end
        binding.options(options, fields, name)
        local generator = options.generator
        if generator ~= nil then
            assert(options.seed == nil, name .. " accepts either seed or generator")
            assert(prng.is_generator(generator), name .. " generator must be a random generator")
        else
            local seed = options.seed
            if seed == nil then seed = math.random(0, 2^53 - 1) end
            generator = prng.generator(seed)
        end
        local layer = Module(run)
        layer.probability, layer.generator = probability, generator
        return layer
    end
end

local alpha_dropout = {}

alpha_dropout.alpha_apply = apply_alpha
alpha_dropout.validate_probability = validate_probability
alpha_dropout.AlphaDropout = constructor("AlphaDropout", alpha_forward)
alpha_dropout.FeatureAlphaDropout = constructor("FeatureAlphaDropout", feature_forward)

function alpha_dropout.alpha_dropout(input, probability, source)
    if probability == nil then probability = 0.5 end
    validate_probability(probability, "alpha_dropout")
    return apply_alpha(input, probability, source, nil, "alpha_dropout")
end

function alpha_dropout.feature_alpha_dropout(input, probability, source)
    if probability == nil then probability = 0.5 end
    validate_probability(probability, "feature_alpha_dropout")
    local state = assert(tensor.state(input), "feature_alpha_dropout expects a tensor")
    assert(#state.shape >= 2, "feature_alpha_dropout expects at least two dimensions")
    local mask_shape = {}
    for axis = 1, #state.shape do
        mask_shape[axis] = (axis == 1 or axis == #state.shape) and state.shape[axis] or 1
    end
    return apply_alpha(input, probability, source, mask_shape, "feature_alpha_dropout")
end

return alpha_dropout
