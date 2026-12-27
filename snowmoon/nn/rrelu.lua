-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local prng = require("snowmoon.core.prng")
local random = require("snowmoon.ops.random")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local rrelu = {}

local function settings(options, allow_training)
    if options == nil then options = {} end
    assert(type(options) == "table", "RReLU options must be a table")
    for key in pairs(options) do
        assert(key == "lower" or key == "upper" or key == "seed" or key == "generator"
            or (allow_training and key == "training"),
            "unknown RReLU option: " .. tostring(key))
    end
    if allow_training then
        assert(options.training == nil or type(options.training) == "boolean",
            "rrelu training must be a boolean")
    end
    local lower = options.lower == nil and 1 / 8 or options.lower
    local upper = options.upper == nil and 1 / 3 or options.upper
    assert(type(lower) == "number" and lower == lower and lower >= 0 and lower <= upper and upper < math.huge,
        "RReLU lower and upper must satisfy 0 <= lower <= upper < inf")
    assert(type(upper) == "number" and upper == upper and upper < math.huge,
        "RReLU lower and upper must satisfy 0 <= lower <= upper < inf")
    return lower, upper, options.seed, options.generator
end

local function forward(self, input)
    local state = tensor.state(input)
    assert(state, "RReLU expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "RReLU expects a float32, float64, or bfloat16 tensor")
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local slope
    if self:training_mode() ~= true then
        slope = (self.lower + self.upper) * 0.5
        local result = registry.call("where", registry.call("le", 0, value), value, value * slope)
        return narrow and result:cast("bfloat16") or result
    end
    slope = random.rand(state.shape, self.generator, { device = state.buffer.device, dtype = "float32" })
    slope = slope * (self.upper - self.lower) + self.lower
    if value:dtype() == "float64" then slope = slope:cast("float64") end
    local result = registry.call("where", registry.call("le", 0, value), value, value * slope)
    return narrow and result:cast("bfloat16") or result
end

function rrelu.RReLU(options)
    local lower, upper, seed, generator = settings(options, false)
    capture.require_eager("creating a RReLU module")
    replay.reject("creating a RReLU module")
    if generator ~= nil then
        assert(seed == nil and prng.is_generator(generator), "RReLU generator must be a random generator without seed")
    else
        if seed == nil then seed = math.random(0, 2^53 - 1) end
        generator = prng.generator(seed)
    end
    local layer = Module(forward)
    layer.lower, layer.upper, layer.generator = lower, upper, generator
    return layer
end

function rrelu.rrelu(input, options)
    local training = options ~= nil and options.training
    local lower, upper, seed, generator = settings(options, true)
    if training ~= true then
        local state = assert(tensor.state(input), "RReLU expects a tensor")
        local format = state.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "RReLU expects a float32, float64, or bfloat16 tensor")
        local narrow = format == "bfloat16"
        local value = narrow and input:cast("float32") or input
        local slope = (lower + upper) * 0.5
        local result = registry.call("where", registry.call("le", 0, value), value, value * slope)
        return narrow and result:cast("bfloat16") or result
    end
    local layer = rrelu.RReLU({ lower = lower, upper = upper, seed = seed, generator = generator })
    layer:train()
    return layer(input)
end

return rrelu
